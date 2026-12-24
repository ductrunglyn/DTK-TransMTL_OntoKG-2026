import re
import unicodedata
import numpy as np
from typing import List
from rouge_score import rouge_scorer
import logging
logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)
_CHAR_RE = re.compile(r"\w", flags=re.UNICODE)


def syllable_tokens(text: str) -> List[str]:
    return _WORD_RE.findall(unicodedata.normalize("NFC", str(text).lower()))


class SyllableTokenizer:
    def tokenize(self, text):
        return syllable_tokens(text)


def make_rouge_scorer(types=("rouge1", "rouge2", "rougeL")):
    return rouge_scorer.RougeScorer(list(types), use_stemmer=False, tokenizer=SyllableTokenizer())


def cut_at_eos(ids, eos_idx):
    ids = [int(i) for i in ids]
    if eos_idx is not None and int(eos_idx) in ids:
        return ids[:ids.index(int(eos_idx))]
    return ids


def _syllable_span(text: str, start: int, end: int):
    while start < end and not _CHAR_RE.match(text[start]):
        start += 1
    while end > start and not _CHAR_RE.match(text[end - 1]):
        end -= 1
    if start >= end:
        return None
    while start > 0 and _CHAR_RE.match(text[start - 1]):
        start -= 1
    while end < len(text) and _CHAR_RE.match(text[end]):
        end += 1
    return start, end


def bioes_to_keyphrases(tags, offsets, text: str) -> List[str]:
    spans, cur = [], None
    for t, tag in enumerate(tags):
        tag = int(tag)
        if tag == 0:
            if cur:
                spans.append(cur)
            cur = None
        elif tag == 4:
            if cur:
                spans.append(cur)
            cur = None
            spans.append((t, t))
        elif tag == 1:
            if cur:
                spans.append(cur)
            cur = (t, t)
        elif tag == 2:
            cur = (cur[0], t) if cur else (t, t)
        elif tag == 3:
            spans.append((cur[0], t) if cur else (t, t))
            cur = None
    if cur:
        spans.append(cur)
    out, seen = [], set()
    for first, last in spans:
        if last >= len(offsets):
            continue
        span = _syllable_span(text, offsets[first][0], offsets[last][1])
        if span is None:
            continue
        phrase = text[span[0]:span[1]]
        key = " ".join(phrase.lower().split())
        if key and key not in seen:
            seen.add(key)
            out.append(phrase)
    return out

def normalize_phrase(phrase: str) -> str:
    p = phrase.replace("_", " ").lower().strip()
    p = " ".join(p.split())
    return p

def unique_preserve_order(seq: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in seq:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

def token_labels_to_keyphrases(decoded_seq: List[int], token_words: List[str]):
    """
    Convert numeric BIOES sequence + token words -> list of keyphrase strings
    decoded_seq: list[int] tags (0..4)
    token_words: list[str] words aligned
    """
    L = min(len(decoded_seq), len(token_words))
    kws = []
    i = 0
    cur = []
    while i < L:
        tag = int(decoded_seq[i])
        if tag == 4:  # S
            if cur:
                kws.append(" ".join(cur)); cur=[]
            kws.append(token_words[i])
            i += 1
            continue
        if tag == 1:  # B
            if cur:
                kws.append(" ".join(cur)); cur=[]
            cur = [token_words[i]]
            j = i+1
            while j < L and decoded_seq[j] in (2,3):
                cur.append(token_words[j])
                if decoded_seq[j] == 3:
                    break
                j += 1
            kws.append(" ".join(cur))
            cur = []
            i = j+1
            continue
        # Unexpected O or I/E tag
        i += 1
    kws = [normalize_phrase(k) for k in kws if k.strip()]
    return unique_preserve_order(kws)

def evaluate_keyphrase_lists(predictions: List[List[str]], groundtruth: List[List[str]]):
    assert len(predictions) == len(groundtruth)
    total = len(predictions)
    pred_count = 0
    true_count = 0
    match = 0
    for p, g in zip(predictions, groundtruth):
        ps = set([normalize_phrase(x) for x in p])
        gs = set([normalize_phrase(x) for x in g])
        pred_count += len(ps)
        true_count += len(gs)
        match += len(ps & gs)
    precision = match / pred_count if pred_count > 0 else 0.0
    recall = match / true_count if true_count > 0 else 0.0
    f1 = (2*precision*recall / (precision+recall)) if (precision+recall) > 0 else 0.0
    return {"Precision": precision, "Recall": recall, "F1-score": f1}

def evaluate_summaries(preds: List[str], refs: List[str]):
    """
    Compute mean ROUGE1,2,3,L (f-measure) across lists of strings.
    """
    scorer = make_rouge_scorer(["rouge1", "rouge2", "rouge3", "rougeL"])
    r1, r2, r3, rl = [], [], [], []
    for p, r in zip(preds, refs):
        scores = scorer.score(r, p)
        r1.append(scores["rouge1"].fmeasure)
        r2.append(scores["rouge2"].fmeasure)
        r3.append(scores["rouge3"].fmeasure)
        rl.append(scores["rougeL"].fmeasure)
    return {
        "ROUGE1": float(np.mean(r1)) if r1 else 0.0,
        "ROUGE2": float(np.mean(r2)) if r2 else 0.0,
        "ROUGE3": float(np.mean(r3)) if r3 else 0.0,
        "ROUGEL": float(np.mean(rl)) if rl else 0.0,
    }


def _ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def novel_ngram_ratio(pred_text: str, source_text: str, n: int = 2) -> float:
    pred_ngrams = _ngrams(syllable_tokens(pred_text), n)
    if not pred_ngrams:
        return 0.0
    return len(pred_ngrams - _ngrams(syllable_tokens(source_text), n)) / len(pred_ngrams)


def _phrase_syllables(text: str) -> List[str]:
    return syllable_tokens(str(text).replace("_", " "))


def _is_present(phrase: str, source_tokens: List[str]) -> bool:
    tokens = _phrase_syllables(phrase)
    n = len(tokens)
    if n == 0 or n > len(source_tokens):
        return False
    return any(source_tokens[i:i + n] == tokens for i in range(len(source_tokens) - n + 1))


def _prf(match: int, n_pred: int, n_gold: int):
    precision = match / n_pred if n_pred else 0.0
    recall = match / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"Precision": precision, "Recall": recall, "F1-score": f1}


def evaluate_keyphrase_full(predictions, groundtruth, sources):
    assert len(predictions) == len(groundtruth) == len(sources)
    micro = [0, 0, 0]
    present = [0, 0, 0]
    absent = [0, 0, 0]
    doc_f1 = []
    for p, g, source in zip(predictions, groundtruth, sources):
        ps = {normalize_phrase(x) for x in p if str(x).strip()}
        gs = {normalize_phrase(x) for x in g if str(x).strip()}
        tokens = _phrase_syllables(source)
        ps_present = {x for x in ps if _is_present(x, tokens)}
        gs_present = {x for x in gs if _is_present(x, tokens)}
        doc_f1.append(_prf(len(ps & gs), len(ps), len(gs))["F1-score"])
        for total, a, b in ((micro, ps, gs),
                            (present, ps_present, gs_present),
                            (absent, ps - ps_present, gs - gs_present)):
            total[0] += len(a & b)
            total[1] += len(a)
            total[2] += len(b)
    return {
        "micro": _prf(*micro),
        "macro_F1": float(np.mean(doc_f1)) if doc_f1 else 0.0,
        "present": _prf(*present),
        "absent": _prf(*absent),
    }
