import math
import time
import logging
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from rouge_score import rouge_scorer
from .data import get_loaders, get_loaders_presplit
from .model import TransformerMTL
from .preprocessing import load_fasttext_bin_embeddings, seed_everything, convert_tags_to_keyphrases
from .evaluation import evaluate_keyphrase_lists
from .bridge import OntoKGBridge
from .losses import (
    compute_summary_loss_from_logits,
    compute_summary_loss_from_logprobs,
    compute_key_loss_from_raw,
    compute_entropy_regularizer,
    combine_task_losses,
    ensure_decoder_sos,
    subword_labels_to_word_labels_fallback,
    load_checkpoint_state,
)
logger = logging.getLogger("train_v2")
logger.setLevel(logging.INFO)
# Copy stdout to the training log
class _TeeLogger:
    """Send every print() to both the screen and the log file.
    Progress bars (text with a carriage return) are not written to the file.
    """
    def __init__(self, stream, fpath):
        self._s = stream
        self._f = open(fpath, "a", buffering=1, encoding="utf-8")
    def write(self, data):
        self._s.write(data)
        if "\r" not in data:
            self._f.write(data)
    def flush(self):
        self._s.flush()
        self._f.flush()
    def __getattr__(self, name):
        return getattr(self._s, name)
# Lower bound of the summary loss weight
MIN_SUM_WEIGHT  = 0.25
SUM_LOGIT_FLOOR = math.log(MIN_SUM_WEIGHT / (1.0 - MIN_SUM_WEIGHT))   # ≈ -1.099
def _param_count(params):
    return sum(p.numel() for p in params if p is not None)
# Decode ids to text with tokenizer.decode() (BPE-aware)
def _decode_ids_to_text(ids, tokenizer, idx2word, pad_idx, cls_idx, sep_idx):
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
    return " ".join(idx2word[i] for i in filtered).strip()
# Summary loss that matches the model output
def _compute_summary_loss(out, tgt_sum, pad_idx, ignore_index, label_smoothing, device):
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
# Unpack a batch (8-tuple that includes article_ids)
def _unpack_batch(batch):
    if len(batch) == 8:
        src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts, article_ids = batch
    elif len(batch) == 7:
        src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts = batch
        article_ids = None
    else:
        src, tgt_sum, attn, labels = batch[:4]
        raw_texts = token_maps = word_texts = article_ids = None
    return src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts, article_ids
def train_one_epoch(
    model, train_loader, optimizer_model, optimizer_w, device,
    pad_idx, ignore_index, label_smoothing, entropy_lambda, clip_norm,
    weight_update_per_batch=True,
    update_weights_enabled=True,
    loss_norm_alpha=0.99,
    avg_sum=1.0,
    avg_key=1.0,
    weight_softmax_temp=1.0,
    use_pcgrad=True,
    bridge=None,  # OntoKGBridge; None = baseline
):
    model.train()
    sum_batch_loss = 0.0
    n_examples     = 0
    params = [p for p in model.parameters() if p.requires_grad and p is not model.weight_logits]
    eps    = 1e-8
    for batch in train_loader:
        src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts, article_ids = _unpack_batch(batch)
        src     = src.to(device)
        tgt_sum = tgt_sum.to(device)
        labels  = labels.to(device)
        tgt_sum = ensure_decoder_sos(tgt_sum, model, device)

        # None when OntoKG is off
        kg_batch = bridge.build_kg_batch(article_ids) if (bridge is not None and article_ids is not None) else None

        out     = model(inp=src, tar=tgt_sum, labels=labels, task="both", training=True, kg_batch=kg_batch)
        # NLL with the copy mechanism, cross-entropy otherwise
        L_sum       = _compute_summary_loss(out, tgt_sum, pad_idx, ignore_index, label_smoothing, device)
        L_key       = compute_key_loss_from_raw(out.get("key_nll", None), device)
        ent_contrib = compute_entropy_regularizer(out.get("mmoe_gate_probs"), entropy_lambda)
        s_val   = float(L_sum.detach().cpu().item()) if isinstance(L_sum, torch.Tensor) else float(L_sum)
        k_val   = float(L_key.detach().cpu().item()) if isinstance(L_key, torch.Tensor) else float(L_key)
        avg_sum = loss_norm_alpha * avg_sum + (1.0 - loss_norm_alpha) * s_val
        avg_key = loss_norm_alpha * avg_key + (1.0 - loss_norm_alpha) * k_val
        norm_L_sum = L_sum / (avg_sum + eps)
        norm_L_key = L_key / (avg_key + eps)
        if use_pcgrad:
            optimizer_model.zero_grad()
            if L_sum.requires_grad:
                L_sum.backward(retain_graph=True)
            grads_sum = [p.grad.clone() if p.grad is not None else None for p in params]
            optimizer_model.zero_grad()
            if L_key.requires_grad:
                L_key.backward(retain_graph=True)
            grads_key = [p.grad.clone() if p.grad is not None else None for p in params]
            optimizer_model.zero_grad()
            task_grads = [grads_sum, grads_key]
            T          = len(task_grads)
            for i in range(T):
                # Asymmetric PCGrad: when the two gradients conflict, only the keyphrase gradient is
                # projected. Projecting the summary gradient as well lowered ROUGE.
                if i == 0:
                    continue
                gi = task_grads[i]
                for j in range(T):
                    if i == j: continue
                    gj = task_grads[j]
                    for k, (gik, gjk) in enumerate(zip(gi, gj)):
                        if gik is None or gjk is None: continue
                        dot = (gik * gjk).sum()
                        if dot < 0:
                            gj_norm2 = (gjk * gjk).sum()
                            if gj_norm2.item() > 0:
                                gi[k] = gik - (dot / (gj_norm2 + 1e-12)) * gjk
            combined = []
            for k in range(len(params)):
                g_total = None
                for t in range(T):
                    gt = task_grads[t][k]
                    if gt is None: continue
                    g_total = gt.clone() if g_total is None else g_total + gt
                combined.append(None if g_total is None else g_total / float(T))
            for p, g in zip(params, combined):
                p.grad = None if g is None else g.to(p.device)
            torch.nn.utils.clip_grad_norm_(params, max_norm=clip_norm)
            optimizer_model.step()
            if update_weights_enabled and weight_update_per_batch:
                optimizer_w.zero_grad()
                w_probs = torch.softmax(model.weight_logits / float(weight_softmax_temp), dim=0)
                (w_probs[0] * norm_L_sum.detach() + w_probs[1] * norm_L_key.detach()).backward()
                optimizer_w.step()
                with torch.no_grad():
                    if (model.weight_logits[0] - model.weight_logits[1]).item() < SUM_LOGIT_FLOOR:
                        model.weight_logits[0] = model.weight_logits[1] + SUM_LOGIT_FLOOR
                w_after = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_after[0].item() * s_val + w_after[1].item() * k_val)
            else:
                w_curr = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_curr[0].item() * s_val + w_curr[1].item() * k_val)
        else:
            optimizer_model.zero_grad(); optimizer_w.zero_grad()
            loss_for_model, _, _ = combine_task_losses(L_sum, L_key, model.weight_logits)
            if ent_contrib != 0.0:
                loss_for_model = loss_for_model - ent_contrib
            loss_for_model.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer_model.step()
            if update_weights_enabled and weight_update_per_batch:
                optimizer_w.zero_grad()
                w_probs = torch.softmax(model.weight_logits / float(weight_softmax_temp), dim=0)
                (w_probs[0] * norm_L_sum.detach() + w_probs[1] * norm_L_key.detach()).backward()
                optimizer_w.step()
                with torch.no_grad():
                    if (model.weight_logits[0] - model.weight_logits[1]).item() < SUM_LOGIT_FLOOR:
                        model.weight_logits[0] = model.weight_logits[1] + SUM_LOGIT_FLOOR
                w_after = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_after[0].item() * s_val + w_after[1].item() * k_val)
            else:
                w_curr = torch.softmax(model.weight_logits.detach() / float(weight_softmax_temp), dim=0)
                recorded_loss = float(w_curr[0].item() * s_val + w_curr[1].item() * k_val)
        sum_batch_loss += recorded_loss * src.size(0)
        n_examples     += src.size(0)
    return sum_batch_loss / n_examples if n_examples > 0 else 0.0, avg_sum, avg_key
def validate(
    model, val_loader, device, pad_idx, ignore_index, label_smoothing,
    idx2word, tokenizer=None, use_fallback_mapper=False, bridge=None,
    rouge_max_samples=2500,  # number of samples decoded to compute ROUGE
):
    model.eval()
    val_sum_loss  = 0.0
    val_key_loss  = 0.0
    val_n         = 0
    n_rouge_done  = 0
    rouge1_scores = []
    all_pred_kws  = []
    all_gold_kws  = []
    scorer        = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=False)
    try:
        from .data import subword_labels_to_word_labels
    except Exception:
        subword_labels_to_word_labels = None
    use_fallback = (subword_labels_to_word_labels is None) or use_fallback_mapper
    with torch.no_grad():
        for batch in val_loader:
            src, tgt_sum, attn, labels, raw_texts, token_maps, word_texts, article_ids = _unpack_batch(batch)
            src     = src.to(device)
            tgt_sum = tgt_sum.to(device)
            labels  = labels.to(device)
            tgt_sum_sos = ensure_decoder_sos(tgt_sum, model, device)

            kg_batch = bridge.build_kg_batch(article_ids) if (bridge is not None and article_ids is not None) else None

            # Teacher-forced pass, used only for the loss
            out = model(inp=src, tar=tgt_sum_sos, labels=labels, task="both", training=False, kg_batch=kg_batch)
            loss_s = _compute_summary_loss(out, tgt_sum_sos, pad_idx, ignore_index, label_smoothing, device)
            key_nll = out.get("key_nll", torch.tensor(0.0, device=device))
            loss_k  = key_nll if isinstance(key_nll, torch.Tensor) else torch.tensor(float(key_nll), device=device)
            # Greedy generation for ROUGE is the slowest part of validation, so only the first
            # rouge_max_samples are decoded (the loader is not shuffled: same subset every epoch).
            # Loss and keyphrase F1 use the whole validation set.
            if n_rouge_done < rouge_max_samples:
                gen_ids_list = model.greedy_decode_batch(src, max_len=model.max_len_out, kg_batch=kg_batch)
                n_rouge_done += src.size(0)
            else:
                gen_ids_list = None
            key_decoded = out.get("key_decoded", None)
            key_dec_np  = key_decoded.cpu().numpy() if key_decoded is not None else None
            B      = src.size(0)
            tgt_np = tgt_sum_sos.cpu().numpy()
            for i in range(B):
                token_words = word_texts[i] if word_texts is not None else [
                    idx2word[int(idx)] if 0 <= int(idx) < len(idx2word) else "<unk>"
                    for idx in src.cpu().numpy()[i].tolist() if int(idx) != pad_idx
                ]
                num_words = len(token_words)
                if gen_ids_list is not None:
                    ref_text = _decode_ids_to_text(
                        tgt_np[i].tolist(), tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                    )
                    pred_text = _decode_ids_to_text(
                        gen_ids_list[i], tokenizer, idx2word, pad_idx, model.cls_idx, model.sep_idx
                    )
                    try:
                        score = scorer.score(ref_text, pred_text)
                        rouge1_scores.append(score["rouge1"].fmeasure)
                    except Exception:
                        pass
                token_map = token_maps[i] if token_maps is not None else None
                label_row = labels.cpu().numpy()[i].tolist()
                sub_len   = min(len(token_map), len(label_row)) if token_map is not None else len(label_row)
                sub_pred  = [int(x) for x in key_dec_np[i][:sub_len]] if key_dec_np is not None else []
                sub_gold  = [int(x if x != ignore_index else 0) for x in label_row[:sub_len]]
                if token_map is not None and num_words > 0:
                    mapper = (
                        subword_labels_to_word_labels_fallback if use_fallback
                        else subword_labels_to_word_labels
                    )
                    word_pred_labels = mapper(sub_pred, token_map, num_words) if sub_pred else [0] * num_words
                    word_gold_labels = mapper(sub_gold, token_map, num_words)
                else:
                    word_pred_labels = sub_pred[:num_words] if sub_pred else []
                    word_gold_labels = sub_gold[:num_words]
                all_pred_kws.append(
                    convert_tags_to_keyphrases(word_pred_labels, token_words) if word_pred_labels else []
                )
                all_gold_kws.append(
                    convert_tags_to_keyphrases(word_gold_labels, token_words) if word_gold_labels else []
                )
                val_n += 1
            val_sum_loss += float(loss_s.item()) * B
            val_key_loss += float(loss_k.item()) * B
    val_sum_loss /= val_n if val_n > 0 else 1
    val_key_loss /= val_n if val_n > 0 else 1
    r1  = float(np.mean(rouge1_scores)) if rouge1_scores else 0.0
    key_res = evaluate_keyphrase_lists(all_pred_kws, all_gold_kws)
    kf1 = key_res["F1-score"]
    val_score = 2.0 * r1 + kf1
    return {
        "val_sum_loss": val_sum_loss,
        "val_key_loss": val_key_loss,
        "rouge1": r1,
        "key_f1": kf1,
        "val_score": val_score,
        "all_pred_kws": all_pred_kws,
        "all_gold_kws": all_gold_kws,
    }
def train_model(
    data_path, save_score_path, pad_idx, label_smoothing, pretrained_vec_path,
    num_layers, d_model, num_heads, dff, len_in, len_out, dropout, freeze_embeddings,
    mmoe_num_experts, mmoe_expert_hidden, mmoe_gate_hidden, mmoe_dropout,
    mmoe_use_residual, mmoe_gate_temperature, mmoe_residual_scale, lr, weight_decay,
    num_epochs, warmup_mmoe, entropy_lambda, clip_norm, ignore_index,
    num_workers, batch_size, use_mmoe, device, size_vocab,
    # OntoKG
    use_ontokg=False, entity_emb_path=None, entity_idx_path=None,
    # Pre-split data: separate train/val files, vocabulary built on tokenizer_csv
    train_csv=None, val_csv=None, tokenizer_csv=None, finetune_key_from=None,
    save_sumbest=True,  # also save the checkpoint with the best ROUGE-1
):
    import os as _os
    import sys as _sys
    # Training log next to the checkpoint (appended across runs)
    _log_path = _os.path.splitext(save_score_path)[0] + "_train.log"
    if not isinstance(_sys.stdout, _TeeLogger):
        _sys.stdout = _TeeLogger(_sys.stdout, _log_path)
    print(f"\n===== TRAIN SESSION {time.strftime('%Y-%m-%d %H:%M:%S')} | log → {_log_path} =====")
    finetune_key_from = finetune_key_from or _os.environ.get("OKG_FINETUNE_FROM") or None
    # MMoE is part of the proposed model, so None means ON. Pass use_mmoe=False for the ablation.
    if use_mmoe is None:
        logger.warning("use_mmoe=None: MMoE is switched ON for training.")
        use_mmoe = True

    summary_lr_mult     = 2.0
    crf_lr_mult         = 1.0
    weight_lr_mult      = 5.0
    weight_update_per_batch = True
    loss_norm_alpha     = 0.99
    weight_softmax_temp = 1.0
    patience            = 5
    # Epochs in which ROUGE-1 still improves are not counted (see below)
    early_stop_patience = 25
    _seed = int(_os.environ.get("TM_SEED", "42"))
    seed_everything(_seed)
    print(f"[SEED] {_seed}")
    print(f"Using device: {device}")
    if train_csv is not None and val_csv is not None:
        # Pre-split mode: separate train/val files and a fixed vocabulary
        print(f"[data] Pre-split: train={train_csv} | val={val_csv} | "
              f"tokenizer corpus={tokenizer_csv or train_csv}")
        train_loader, val_loader, _, vocab, pad_idx, word2idx, idx2word, _, ds = get_loaders_presplit(
            train_csv, val_csv, val_csv, tokenizer_csv or data_path,
            len_in, len_out, num_workers, batch_size, vocab_size=size_vocab, min_freq=3,
        )
    else:
        # Legacy mode: split the given CSV 60/20/20
        train_loader, val_loader, _, vocab, pad_idx, word2idx, idx2word, _, ds = get_loaders(
            data_path, len_in, len_out, num_workers, batch_size,
            val_ratio=0.2, test_ratio=0.2, seed=42, min_freq=3, vocab_size=size_vocab,
        )
    tokenizer = getattr(ds, "tokenizer", None)
    if tokenizer is None:
        logger.warning("Dataset has no .tokenizer; ROUGE falls back to ids_to_text.")
    emb_matrix = load_fasttext_bin_embeddings(word2idx, pretrained_vec_path, d_model, pad_idx)
    print("Initializing TransformerMTL...")
    model = TransformerMTL(
        num_layers=num_layers, d_model=d_model, num_heads=num_heads, dff=dff,
        max_len_in=len_in, max_len_out=len_out, dropout=dropout,
        emb_matrix=emb_matrix, word2idx=word2idx, idx2word=idx2word,
        num_key_labels=5, freeze_embeddings=freeze_embeddings,
        mmoe_num_experts=mmoe_num_experts, mmoe_expert_hidden=mmoe_expert_hidden,
        mmoe_gate_hidden=mmoe_gate_hidden, pad_idx=pad_idx,
        mmoe_dropout=mmoe_dropout, mmoe_use_residual=mmoe_use_residual,
        mmoe_gate_temperature=mmoe_gate_temperature,
        mmoe_residual_scale=mmoe_residual_scale, use_mmoe=use_mmoe,
        use_copy=True,
        use_ontokg=use_ontokg, kg_in_dim=768, kg_num_relations=9,
    )
    model = model.to(device)

    # Two-stage fine-tuning: frozen backbone, train only the keyphrase branch and its graph layers
    if finetune_key_from is not None:
        _state = load_checkpoint_state(finetune_key_from, device)
        _missing, _unexpected = model.load_state_dict(_state, strict=False)
        print(f"[FT] Backbone loaded from {finetune_key_from} "
              f"(missing {len(_missing)}: new fusion/graph layers; unexpected {len(_unexpected)})")
        _trainable_mods = [model.final_key_proj, model.crf_decoder]
        if getattr(model, "graph_encoder", None) is not None:
            _trainable_mods.append(model.graph_encoder)
        if getattr(model, "gated_fusion", None) is not None:
            _trainable_mods.append(model.gated_fusion)
        _trainable_ids = {id(p) for m in _trainable_mods for p in m.parameters()}
        for p in model.parameters():
            p.requires_grad = id(p) in _trainable_ids
        n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[FT] Backbone FROZEN. Training only the key head + CRF + fusion + GraphEncoder ({n_tr:,} parameters).")

    bridge = OntoKGBridge(
        d_model=d_model, enabled=use_ontokg,
        entity_emb_path=entity_emb_path, entity_idx_path=entity_idx_path,
    )

    weight_logits = nn.Parameter(torch.zeros(2, device=device))
    model.register_parameter("weight_logits", weight_logits)
    with torch.no_grad():
        model.weight_logits.data = torch.tensor([0.2, 0.0], device=device)
    crf_params       = list(model.crf_decoder.parameters()) + list(model.final_key_proj.parameters())
    crf_param_ids    = {id(p) for p in crf_params}
    weight_logits_id = id(weight_logits)
    summary_keywords = ["summary", "sum", "decoder", "dec", "final", "out_proj", "generator", "decode"]
    key_keywords     = ["key", "crf", "final_key", "key_proj"]
    copy_keywords    = ["copy_gate"]
    # Learning-rate groups. The graph layers of the keyphrase branch use a lower rate, because
    # large updates made the CRF collapse. The summary fusion needs the full rate to open its gate.
    kg_keywords      = ["graph_encoder", "gated_fusion"]
    kgsum_keywords   = ["kg_sum_fusion"]
    summary_params = []
    other_params   = []
    kg_params      = []
    kgsum_params   = []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        pid   = id(p)
        lname = name.lower()
        if pid in crf_param_ids or pid == weight_logits_id: continue
        if any(k in lname for k in kgsum_keywords):
            kgsum_params.append(p)
            continue
        if any(k in lname for k in kg_keywords):
            kg_params.append(p)
            continue
        if any(k in lname for k in key_keywords): continue
        if any(k in lname for k in summary_keywords) or any(k in lname for k in copy_keywords):
            summary_params.append(p)
        else:
            other_params.append(p)
    if not summary_params:
        for name, p in model.named_parameters():
            if not p.requires_grad: continue
            if "decoder" in name.lower() and id(p) not in crf_param_ids and id(p) != weight_logits_id:
                summary_params.append(p)
    print("Param group sizes: summary=%d, shared=%d, crf=%d, kg=%d, kgsum=%d" % (
        _param_count(summary_params), _param_count(other_params),
        _param_count(crf_params), _param_count(kg_params), _param_count(kgsum_params)
    ))
    optimizer_model = AdamW(
        [
            {"params": summary_params, "lr": lr * summary_lr_mult},
            {"params": other_params,   "lr": lr},
            {"params": crf_params,     "lr": lr * crf_lr_mult},
  # OKG_KG_LR_MULT
            {"params": kg_params,      "lr": lr * float(_os.environ.get("OKG_KG_LR_MULT", "0.5"))},
            {"params": kgsum_params,   "lr": lr},  # summary fusion
        ],
        weight_decay=weight_decay,
    )
    optimizer_w = AdamW(
        [{"params": [weight_logits], "lr": lr * weight_lr_mult, "weight_decay": 0.0}],
        weight_decay=0.0,
    )
    # min_lr keeps the learning rate from decaying to almost 0 long before training ends
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_model, mode="min", factor=0.5, patience=5, min_lr=5e-6
    )
    avg_sum            = 1.0
    avg_key            = 1.0
    best_val_score     = -1.0
    best_rouge1_seen   = 0.0  # best validation ROUGE-1 so far
    no_improve_counter = 0
    epochs_since_best  = 0
    use_fallback_mapper = False
    # Rescue: the CRF can collapse to predicting only O. Keep a copy of the keyphrase branch at
    # its best F1; if F1 drops below half of that, restore the copy and clear its AdamW state.
    best_key_f1          = 0.0
    _key_best_state      = None
    _last_rescue_epoch   = -10
    _KEY_BRANCH_PREFIXES = ("final_key_proj.", "crf_decoder.",
                            "graph_encoder.", "gated_fusion.")
    _key_branch_params   = list(crf_params)
    if getattr(model, "graph_encoder", None) is not None:
        _key_branch_params += list(model.graph_encoder.parameters())
    if getattr(model, "gated_fusion", None) is not None:
        _key_branch_params += list(model.gated_fusion.parameters())
    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        if finetune_key_from is None and getattr(model, "mmoe", None) is not None:
            frozen = epoch <= warmup_mmoe
            for p in model.mmoe.parameters():
                p.requires_grad = not frozen
        train_loss, avg_sum, avg_key = train_one_epoch(
            model, train_loader, optimizer_model, optimizer_w, device,
            pad_idx, ignore_index, label_smoothing, entropy_lambda, clip_norm,
            weight_update_per_batch=weight_update_per_batch,
            update_weights_enabled=True,
            loss_norm_alpha=loss_norm_alpha,
            avg_sum=avg_sum,
            avg_key=avg_key,
            weight_softmax_temp=weight_softmax_temp,
            use_pcgrad=True,
            bridge=bridge,
        )
        val_res = validate(
            model, val_loader, device, pad_idx, ignore_index, label_smoothing,
            idx2word, tokenizer=tokenizer, use_fallback_mapper=use_fallback_mapper,
            bridge=bridge,
        )
        scheduler.step(val_res["val_sum_loss"])
        w_print = torch.softmax(
            model.weight_logits.detach() / float(weight_softmax_temp), dim=0
        ).cpu().numpy()
        print(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss {train_loss:.4f} | "
            f"Val SumLoss {val_res['val_sum_loss']:.4f} | "
            f"Val KeyLoss {val_res['val_key_loss']:.4f}"
        )
        print(
            f"Metrics: ROUGE1 {val_res['rouge1']:.4f} | "
            f"Key F1 {val_res['key_f1']:.4f} | "
            f"Val Score {val_res['val_score']:.4f} | "
            f"time {(time.time() - t0):.1f}s"
        )
        print(f"Auto-balancing weights: Sum ~ {w_print[0]:.4f}, Key ~ {w_print[1]:.4f}")
        print(f"Running avg norm: avg_sum={avg_sum:.6f}, avg_key={avg_key:.6f}")
        # Log the fusion gates: a bias that never moves means the graph is not being used
        if getattr(model, "kg_sum_fusion", None) is not None:
            print(f"KG gate bias: key={model.gated_fusion.gate.bias.item():+.3f}, "
                  f"sum={model.kg_sum_fusion.gate.bias.item():+.3f}")
        _lr_now = optimizer_model.param_groups[1]["lr"]
        if torch.cuda.is_available():
            _peak = torch.cuda.max_memory_allocated() / 2**30
            torch.cuda.reset_peak_memory_stats()
            print(f"LR (shared): {_lr_now:.2e} | GPU peak: {_peak:.2f} GiB")
        else:
            print(f"LR (shared): {_lr_now:.2e}")
        current_val_score = val_res["val_score"]
        # Best-ROUGE checkpoint. The flag is always computed (early stopping uses it); the file is
        # written only if save_sumbest=True.
        _improved_sum = val_res["rouge1"] > best_rouge1_seen
        if _improved_sum and save_sumbest:
            _sum_path = _os.path.splitext(save_score_path)[0] + "_sumbest.pt"
            torch.save(model.state_dict(), _sum_path)
            print(f"💾 Saved BEST ROUGE1 {val_res['rouge1']:.4f} → {_sum_path}")
        best_rouge1_seen  = max(best_rouge1_seen, val_res["rouge1"])

        # Rescue step (see above)
        if val_res["key_f1"] > best_key_f1:
            best_key_f1 = val_res["key_f1"]
            _key_best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if k.startswith(_KEY_BRANCH_PREFIXES)
            }
        elif (_key_best_state is not None and best_key_f1 >= 0.20
              and val_res["key_f1"] < 0.5 * best_key_f1
              and epoch - _last_rescue_epoch >= 3):  # cooldown
            model.load_state_dict(_key_best_state, strict=False)
            for _p in _key_branch_params:
                optimizer_model.state.pop(_p, None)
            _last_rescue_epoch = epoch
            print(f"[RESCUE] Key F1 {val_res['key_f1']:.4f} < 50% of the peak "
                  f"{best_key_f1:.4f} -> keyphrase branch restored, AdamW state cleared.")

        # Guard: accept a new best checkpoint only if ROUGE-1 is within 8% of its peak, so that a
        # short F1 spike early in training is not selected
        _rouge_ok = val_res["rouge1"] >= 0.92 * best_rouge1_seen
        if current_val_score > best_val_score and _rouge_ok:
            best_val_score     = current_val_score
            no_improve_counter = 0
            epochs_since_best  = 0
            torch.save(model.state_dict(), save_score_path)
            print(f"✅ Saved BEST SCORE model: {current_val_score:.4f} → {save_score_path}")
        else:
            if current_val_score > best_val_score and not _rouge_ok:
                print(f"[GUARD] val_score {current_val_score:.4f} is higher than the best, but "
                      f"ROUGE1 {val_res['rouge1']:.4f} < 92% of the peak {best_rouge1_seen:.4f} "
                      f"-> not saved.")
            no_improve_counter += 1
            # Do not count towards early stopping while ROUGE-1 is still improving
            if _improved_sum:
                epochs_since_best = 0
            else:
                epochs_since_best += 1
            if no_improve_counter >= patience:
                with torch.no_grad():
                    w = torch.softmax(model.weight_logits, dim=0)
                    if w[0].item() < MIN_SUM_WEIGHT:
                        model.weight_logits.data[0] = (
                            model.weight_logits.data[1] + SUM_LOGIT_FLOOR
                        )
                        print(
                            f"[INFO] No improvement + low summary weight "
                            f"({w[0].item():.3f}) -> logits nudged towards the summary task."
                        )
                    else:
                        print(f"[INFO] No improvement in {patience} epochs.")
                no_improve_counter = 0
            if epochs_since_best >= early_stop_patience:
                print(f"EARLY STOP at epoch {epoch}: {early_stop_patience} epochs "
                      f"without improvement (best val_score={best_val_score:.4f}).")
                break
    bridge.close()
    return best_val_score