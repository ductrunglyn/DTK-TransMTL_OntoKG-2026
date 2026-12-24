import logging
import time
import numpy as np
import torch

from .data import get_loaders, get_loader_for_csv
from .model import TransformerMTL
from .preprocessing import load_fasttext_bin_embeddings, seed_everything, ids_to_text
from .losses import (
    compute_summary_loss_from_logits,
    compute_summary_loss_from_logprobs,
    load_checkpoint_state,
    ensure_decoder_sos,
)
from .evaluation import (
    bioes_to_keyphrases,
    cut_at_eos,
    evaluate_keyphrase_full,
    make_rouge_scorer,
    novel_ngram_ratio,
)
from .bridge import OntoKGBridge

seed_everything(42)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("test")


# Decode ids to text with tokenizer.decode() (BPE-aware)
def _decode_ids_to_text(ids, tokenizer, idx2word, pad_idx, cls_idx, sep_idx):
    """Decode with tokenizer.decode() so that byte-level BPE pieces are joined correctly
    ("ng" + "ày" -> "ngày", not "ng ày"). Falls back to ids_to_text() without a tokenizer.
    """
    ids = cut_at_eos(ids, sep_idx)
    filtered = [
        int(i) for i in ids
        if i != pad_idx
        and (cls_idx is None or i != cls_idx)
        and (sep_idx is None or i != sep_idx)
        and 0 <= int(i) < len(idx2word)
    ]
    if not filtered:
        return ""
    if tokenizer is not None:
        try:
            return tokenizer.decode(filtered).strip()
        except Exception:
            pass
    return ids_to_text(filtered, idx2word, pad_idx, cls_idx, sep_idx)


# Summary loss that matches the model output
def _compute_summary_loss(out, tgt_sum, pad_idx, ignore_index, label_smoothing, device):
    """NLL loss when the copy mechanism is on (summary_log_probs), cross-entropy otherwise."""
    log_probs = out.get("summary_log_probs")
    logits    = out.get("summary_logits")

    if log_probs is not None:
        pred_lp = (log_probs[:, :-1, :] if log_probs.size(1) >= 2 else log_probs).contiguous()
        gold    = tgt_sum[:, 1: 1 + pred_lp.size(1)].to(pred_lp.device)
        return compute_summary_loss_from_logprobs(pred_lp, gold, pad_idx, ignore_index)

    if logits is not None:
        pred_lg = (logits[:, :-1, :] if logits.size(1) >= 2 else logits).contiguous()
        gold    = tgt_sum[:, 1: 1 + pred_lg.size(1)].to(pred_lg.device)
        return compute_summary_loss_from_logits(pred_lg, gold, pad_idx, ignore_index, label_smoothing)

    return torch.tensor(0.0, device=device)


def run_test(path_weight, data_path, len_in, len_out, num_workers, batch_size, d_model, pad_idx,
             pretrained_vec_path, num_layers, num_heads, dff, dropout, freeze_embeddings, mmoe_num_experts,
             mmoe_expert_hidden, mmoe_gate_hidden, mmoe_dropout, mmoe_use_residual, mmoe_gate_temperature,
             mmoe_residual_scale, ignore_index, device, use_mmoe, size_vocab,
             # OntoKG
             use_ontokg=False, entity_emb_path=None, entity_idx_path=None,
             tokenizer_csv=None,
             # How the graph is used:
             #   "offline": link the entities of the test article to the train+val graph (read-only)
             #   "online" : offline + add the new entities and relations of the test article
             #   "static" : look up by article_id (only for articles that are already in the graph)
             test_mode="static", okg_data_dir=None, okg_device=None,
             # Decoding
             beam_size=3, len_penalty=0.6,
             # Write per-article predictions for the bootstrap test
             dump_preds_path=None):

    if tokenizer_csv is not None:
        # Pre-split mode: evaluate the whole data_path (test.csv) with the vocabulary of
        # tokenizer_csv (trainval.csv), the one the checkpoint was trained with
        print(f"[data] Pre-split test: evaluating the whole file {data_path} | "
              f"tokenizer corpus={tokenizer_csv}")
        test_loader, vocab, pad_idx, word2idx, idx2word, ds = get_loader_for_csv(
            data_path, tokenizer_csv, len_in, len_out, num_workers, batch_size,
            vocab_size=size_vocab, min_freq=3, shuffle=False,
        )
    else:
        # Legacy mode: split data_path 60/20/20 and use the test part
        _, _, test_loader, vocab, pad_idx, word2idx, idx2word, _, ds = get_loaders(
            data_path, len_in, len_out, num_workers, batch_size,
            val_ratio=0.2, test_ratio=0.2, seed=42, min_freq=3, vocab_size=size_vocab
        )
    tokenizer = getattr(ds, "tokenizer", None)
    if tokenizer is None:
        logger.warning("Tokenizer not found in dataset — ROUGE falls back to ids_to_text.")

    emb_matrix = None
    if pretrained_vec_path is not None:
        emb_matrix = load_fasttext_bin_embeddings(
            word2idx, pretrained_vec_path, d_model, pad_idx
        )

    # The architecture flags must match those used for training
    model = TransformerMTL(
        num_layers=num_layers, d_model=d_model, num_heads=num_heads, dff=dff,
        max_len_in=len_in, max_len_out=len_out, dropout=dropout,
        emb_matrix=emb_matrix, word2idx=word2idx, idx2word=idx2word, num_key_labels=5,
        freeze_embeddings=freeze_embeddings,
        mmoe_num_experts=mmoe_num_experts,
        mmoe_expert_hidden=mmoe_expert_hidden,
        mmoe_gate_hidden=mmoe_gate_hidden,
        mmoe_dropout=mmoe_dropout,
        mmoe_use_residual=mmoe_use_residual,
        mmoe_gate_temperature=mmoe_gate_temperature,
        mmoe_residual_scale=mmoe_residual_scale,
        use_mmoe=use_mmoe,
        use_copy=True,
        use_ontokg=use_ontokg, kg_in_dim=768, kg_num_relations=9,
    )
    model = model.to(device)

    state = load_checkpoint_state(path_weight, device)
    model.load_state_dict(state, strict=False)
    model.eval()

    bridge = OntoKGBridge(
        d_model=d_model, enabled=use_ontokg,
        entity_emb_path=entity_emb_path, entity_idx_path=entity_idx_path,
    )

    # Offline/online: extract and link entities from the test article itself
    augmenter = None
    if use_ontokg and test_mode in ("offline", "online"):
        from OntoKG.module10_online_inference import OnlineKGAugmenter
        _data_dir = okg_data_dir or str(__import__("pathlib").Path(entity_emb_path).resolve().parent.parent)
        augmenter = OnlineKGAugmenter(
            data_dir=_data_dir, entity_emb_path=entity_emb_path,
            entity_idx_path=entity_idx_path, device=okg_device or device,
        )
        logger.info(f"OntoKG test_mode={test_mode}: using OnlineKGAugmenter (data_dir={_data_dir})")
    elif use_ontokg:
        logger.info(f"OntoKG test_mode={test_mode}: static graph lookup by article_id.")

    scorer       = make_rouge_scorer(["rouge1", "rouge2", "rougeL"])
    rouge1_list  = []; rouge2_list = []; rougel_list = []
    all_pred_kws = []; all_gold_kws = []
    all_pred_sums = []; all_src_texts = []
    total_sum_loss = 0.0; total_key_loss = 0.0; n_samples = 0
    dump_records = [] if dump_preds_path else None

    logger.info(f"Running evaluation on test set... (beam_size={beam_size}, len_penalty={len_penalty})")
    start = time.time()

    with torch.no_grad():
        for batch in test_loader:
            src, tgt_sum, attn, labels, raw_texts, article_ids, keywords = batch

            src    = src.to(device); tgt_sum = tgt_sum.to(device); labels = labels.to(device)
            B_cur  = src.size(0)

            # Subgraphs of the batch: from the article text (offline/online) or by article_id (static)
            if augmenter is not None:
                kg_batch = augmenter.build_kg_batch(list(raw_texts), mode=test_mode)
            else:
                kg_batch = bridge.build_kg_batch(article_ids)

            # The target must start with SOS, as in training
            tgt_sum_sos = ensure_decoder_sos(tgt_sum, model, device)
            out = model(inp=src, tar=tgt_sum_sos, labels=labels, task="both",
                        training=False, kg_batch=kg_batch)
            key_nll = out.get("key_nll", 0.0)

            # Beam search; greedy decoding if it fails
            gen_ids_list = None
            try:
                gen_ids_list = model.beam_search_generate_batch(
                    src, model.max_len_out, beam_size=beam_size,
                    len_penalty=len_penalty, n_gram_block=3,
                    kg_batch=kg_batch
                )
            except Exception as e:
                logger.debug(f"Beam search failed → fallback greedy: {e}")
                try:
                    gen_ids_list = model.greedy_decode_batch(src, max_len=model.max_len_out,
                                                             kg_batch=kg_batch)
                except Exception as e2:
                    logger.debug(f"Greedy decode also failed: {e2}")
                    gen_ids_list = [[] for _ in range(B_cur)]

            key_decoded = out.get("key_decoded")
            if key_decoded is not None and isinstance(key_decoded, torch.Tensor):
                key_decoded = key_decoded.cpu().numpy()

            tgt_np = tgt_sum_sos.cpu().numpy()

            for i in range(B_cur):
                ref_ids  = tgt_np[i].tolist()
                ref_text = _decode_ids_to_text(
                    ref_ids, tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                )

                gen_seq  = gen_ids_list[i] if i < len(gen_ids_list) else []
                pred_ids = list(gen_seq) if isinstance(gen_seq, (list, tuple, np.ndarray)) else []
                pred_text = _decode_ids_to_text(
                    pred_ids, tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                )

                _r1 = _r2 = _rl = 0.0
                try:
                    score = scorer.score(ref_text, pred_text)
                    _r1, _r2, _rl = (score["rouge1"].fmeasure,
                                     score["rouge2"].fmeasure,
                                     score["rougeL"].fmeasure)
                    rouge1_list.append(_r1)
                    rouge2_list.append(_r2)
                    rougel_list.append(_rl)
                except Exception as e:
                    logger.debug(f"ROUGE scoring failed sample {i}: {e}")

                n_tok   = int(attn[i].sum())
                offsets = tokenizer.encode(raw_texts[i]).offsets[:n_tok]
                _pk = (bioes_to_keyphrases(key_decoded[i][:n_tok], offsets, raw_texts[i])
                       if key_decoded is not None else [])
                _gk = keywords[i]
                all_pred_kws.append(_pk)
                all_gold_kws.append(_gk)
                all_pred_sums.append(pred_text)
                all_src_texts.append(raw_texts[i])
                if dump_records is not None:
                    dump_records.append({"pred_kws": _pk, "gold_kws": _gk,
                                         "r1": _r1, "r2": _r2, "rl": _rl,
                                         "pred_sum": pred_text, "ref_sum": ref_text})
                n_samples += 1

            batch_sum_loss = float(
                _compute_summary_loss(
                    out, tgt_sum_sos, pad_idx, ignore_index,
                    label_smoothing=0.0, device=device
                ).item()
            )
            batch_key_loss = float(key_nll.item()) if isinstance(key_nll, torch.Tensor) else float(key_nll)
            total_sum_loss += batch_sum_loss * B_cur
            total_key_loss += batch_key_loss * B_cur

    bridge.close()
    if augmenter is not None:
        augmenter.close()

    if dump_preds_path and dump_records is not None:
        import pickle as _pkl
        with open(dump_preds_path, "wb") as _f:
            _pkl.dump({"model": path_weight, "records": dump_records}, _f)
        logger.info(f"Wrote {len(dump_records)} predictions -> {dump_preds_path}")

    elapsed = time.time() - start
    logger.info(f"Evaluation finished in {elapsed:.1f}s on {n_samples} samples.")

    rouge1 = float(np.mean(rouge1_list)) if rouge1_list else 0.0
    rouge2 = float(np.mean(rouge2_list)) if rouge2_list else 0.0
    rougel = float(np.mean(rougel_list)) if rougel_list else 0.0

    key_full     = evaluate_keyphrase_full(all_pred_kws, all_gold_kws, all_src_texts)
    key_metrics  = key_full["micro"]
    combine      = (rougel + key_metrics["F1-score"]) / 2
    novel        = {n: float(np.mean([novel_ngram_ratio(p, t, n) for p, t in zip(all_pred_sums, all_src_texts)]))
                    if all_pred_sums else 0.0 for n in (1, 2, 3)}
    avg_sum_loss = total_sum_loss / n_samples if n_samples > 0 else 0.0
    avg_key_loss = total_key_loss / n_samples if n_samples > 0 else 0.0

    lines = [
        f"=== FINAL TEST RESULTS ({'MMoE' if use_mmoe else 'Direct'} | Copy: ON) ===",
        f"Avg Summary Loss: {avg_sum_loss:.4f}",
        f"Avg Key Loss:     {avg_key_loss:.4f}",
        f"ROUGE-1: {rouge1:.4f}",
        f"ROUGE-2: {rouge2:.4f}",
        f"ROUGE-L: {rougel:.4f}",
        f"Keyphrase F1: {key_metrics['F1-score']:.4f} "
        f"(P: {key_metrics['Precision']:.4f}, R: {key_metrics['Recall']:.4f})",
        f"Combine: {combine:.4f}",
        f"Keyphrase macro F1: {key_full['macro_F1']:.4f}",
    ]
    for name in ("present", "absent"):
        m = key_full[name]
        lines.append(f"{name.capitalize()} keyphrase F1: {m['F1-score']:.4f} "
                     f"(P: {m['Precision']:.4f}, R: {m['Recall']:.4f})")
    lines += [f"Novel {n}-gram: {novel[n]:.4f}" for n in (1, 2, 3)]
    for line in lines:
        logger.info(line)

    result_txt_path = path_weight.replace(".pt", "_test_results.txt")
    with open(result_txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    return {
        "avg_sum_loss": avg_sum_loss,
        "avg_key_loss": avg_key_loss,
        "rouge1": rouge1,
        "rouge2": rouge2,
        "rougeL": rougel,
        "key_metrics": key_metrics,
        "key_full": key_full,
        "combine": combine,
        "novel_ngram": novel,
        "n_samples": n_samples,
    }