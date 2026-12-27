import re
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from collections import Counter

from vtn.paths import current_feed, raw_dir
from vtn.paths import out_dir as default_out_dir

try:
    import spacy  # type: ignore
    _SPACY_AVAILABLE = True
except Exception:
    spacy = None  # type: ignore
    _SPACY_AVAILABLE = False

_NEGATION_CUES = {"not", "no", "never", "without", "nor", "failed", "cannot"}
_CLAUSE_BREAKS = {".", ",", ";", ":", "but", "however", "although"}

_NLP = None
_TOKENIZER_PATH = "regex"


def clean_text(s: str) -> str:
    """Normalizes unicode, fixes smart quotes/em dashes, collapses whitespace."""
    if not isinstance(s, str):
        return ""
    s = s.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u2014", "-").replace("\u2013", "-")
    s = re.sub(r'[^\w\s\.\,\;\:\-\!\?]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def tokenize(s: str) -> List[str]:
    """Tokenizes text. Uses spaCy's tokenizer when installed, otherwise a regex fallback.

    The chosen path is logged once per process via ``_TOKENIZER_PATH``.
    """
    global _TOKENIZER_PATH, _NLP
    if _SPACY_AVAILABLE and spacy is not None:
        try:
            if _NLP is None:
                _NLP = spacy.blank("en")
            _TOKENIZER_PATH = "spacy"
            return [t.text.lower() for t in _NLP(clean_text(s)) if t.text.strip()]
        except Exception:
            pass
    _TOKENIZER_PATH = "regex"
    return re.findall(r'\b\w+\b', clean_text(s).lower())


def _tokens_with_breaks(s: str) -> List[str]:
    """Tokenizes but keeps clause punctuation, and spells out "didn't" as "did not"."""
    s = re.sub(r"(?i)\bcan['\u2019]t\b", "can not", s)
    s = re.sub(r"(?i)n['\u2019]t\b", " not", s)
    return re.findall(r"\w+|[.,;:]", clean_text(s).lower())


def _negation_mask(tokens: List[str], window: int = 3) -> List[bool]:
    """Returns a boolean list aligned with ``tokens`` marking tokens inside a negation window."""
    mask = [False] * len(tokens)
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] in _NEGATION_CUES:
            w = 0
            j = i + 1
            while j < n and w < window:
                if tokens[j] in _CLAUSE_BREAKS:
                    break
                mask[j] = True
                j += 1
                w += 1
            i = j
        else:
            i += 1
    return mask


def apply_negation(tokens: List[str], window: int = 3) -> List[str]:
    """Marks tokens following a negation cue with a ``not_`` prefix inside the window.

    Stops at clause punctuation. This is the string-level API; scoring uses
    :func:`_negation_mask` for aligned polarity flipping.
    """
    mask = _negation_mask(tokens, window)
    return [f"not_{t}" if m else t for t, m in zip(tokens, mask)]


def load_lexicon() -> Dict[str, set]:
    """Loads the checked-in finance sentiment lexicon (category -> set of words)."""
    lex_path = Path(__file__).parent / "lexicons" / "finance_sentiment.tsv"
    lexicon: Dict[str, set] = {"positive": set(), "negative": set(), "uncertainty": set(), "litigious": set()}
    if lex_path.exists():
        for line in lex_path.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) == 2:
                cat, word = parts[0].strip(), parts[1].strip()
                if cat in lexicon:
                    lexicon[cat].add(word)
    return lexicon


def compute_tfidf(docs: List[List[str]]) -> Tuple[List[Dict[str, float]], Dict[str, float], List[int]]:
    """Computes tf-idf vectors from scratch using ``collections.Counter`` (no sklearn).

    Args:
        docs: Corpus as a list of token lists.

    Returns:
        ``(tfidf_vectors, idf, doc_token_counts)`` where ``tfidf_vectors[i][term]``
        is the tf-idf weight of ``term`` in document ``i`` and ``idf`` maps each
        term to its inverse document frequency.
    """
    n_docs = len(docs)
    df: Counter = Counter()
    for toks in docs:
        df.update(set(toks))
    idf = {t: math.log(n_docs / (1.0 + d)) + 1.0 for t, d in df.items()}

    vectors: List[Dict[str, float]] = []
    counts: List[int] = []
    for toks in docs:
        tf_counter = Counter(toks)
        total = sum(tf_counter.values()) or 1
        counts.append(sum(tf_counter.values()))
        vec = {t: (c / total) * idf.get(t, 0.0) for t, c in tf_counter.items()}
        vectors.append(vec)
    return vectors, idf, counts


def extract_doc_features(text: str, lexicon: Dict[str, set]) -> dict:
    """Extracts token, vocabulary, ttr, lexicon and negation-adjusted sentiment features for one document."""
    with_breaks = _tokens_with_breaks(text)
    pairs = [(t, m) for t, m in zip(with_breaks, _negation_mask(with_breaks)) if t not in ".,;:"]
    raw_tokens = [t for t, _ in pairs]
    mask = [m for _, m in pairs]

    token_count = len(raw_tokens)
    vocab = set(raw_tokens)
    ttr = len(vocab) / token_count if token_count > 0 else 0.0

    pos_count = sum(1 for t in raw_tokens if t in lexicon["positive"])
    neg_count = sum(1 for t in raw_tokens if t in lexicon["negative"])
    unc_count = sum(1 for t in raw_tokens if t in lexicon["uncertainty"])
    lit_count = sum(1 for t in raw_tokens if t in lexicon["litigious"])

    negated_pos = sum(1 for t, m in zip(raw_tokens, mask) if m and t in lexicon["positive"])
    negated_neg = sum(1 for t, m in zip(raw_tokens, mask) if m and t in lexicon["negative"])

    denom = token_count + 1
    sentiment_without = (pos_count - neg_count) / denom
    polarity = 0.0
    for t, m in zip(raw_tokens, mask):
        if t in lexicon["positive"]:
            polarity += -1.0 if m else 1.0
        elif t in lexicon["negative"]:
            polarity += 1.0 if m else -1.0
    sentiment_with = polarity / denom

    return {
        "token_count": token_count,
        "vocab_size": len(vocab),
        "ttr": round(ttr, 4),
        "positive_count": pos_count,
        "negative_count": neg_count,
        "litigious_count": lit_count,
        "negated_positive_count": negated_pos,
        "negated_negative_count": negated_neg,
        "uncertainty_density": round(unc_count / denom, 6),
        "sentiment_without_negation": round(sentiment_without, 6),
        "sentiment_with_negation": round(sentiment_with, 6),
    }


MIN_WORDS = 250  # shorter sections only point to another document


def attach_to_panel() -> dict:
    """Scores every filing and gives each panel row the latest one filed by that date."""
    out_dir = default_out_dir()
    panel_path, text_path = out_dir / "panel.parquet", raw_dir() / "vendor_c.jsonl"
    if not panel_path.exists() or not text_path.exists():
        raise FileNotFoundError("Panel or vendor C data missing. Get the feeds and run resolve first.")

    panel = pd.read_parquet(panel_path)
    filings = pd.read_json(text_path, lines=True)
    words = filings["body"].str.split().str.len()
    enough = words >= (MIN_WORDS if current_feed() != "synthetic" else 1)
    undated = filings["filed_date"].fillna("") == ""
    docs = filings[enough & ~undated].reset_index(drop=True)
    lexicon = load_lexicon()

    token_lists = [tokenize(t) for t in docs["body"]]
    vectors, _, _ = compute_tfidf(token_lists)
    seen_in: Counter = Counter()
    for tokens in token_lists:
        seen_in.update(set(tokens))
    totals: Counter = Counter()
    for vector in vectors:
        totals.update({t: v for t, v in vector.items() if seen_in[t] <= len(docs) / 2 and not t.isdigit()})

    scored = pd.DataFrame([extract_doc_features(body, lexicon) for body in docs["body"]])
    scored["entity_id"] = docs["cik"]
    scored["filed"] = pd.to_datetime(docs["filed_date"]).astype("datetime64[ns]")
    before, after = scored["sentiment_without_negation"], scored["sentiment_with_negation"]

    per_day = (
        scored.groupby(["entity_id", "filed"], as_index=False)
        .agg(
            sentiment_score=("sentiment_with_negation", "mean"),
            uncertainty_density=("uncertainty_density", "mean"),
            ttr=("ttr", "mean"),
            token_count=("token_count", "sum"),
        )
        .sort_values("filed")
    )
    panel["date"] = pd.to_datetime(panel["date"]).astype("datetime64[ns]")
    dated = panel.dropna(subset=["date"]).sort_values("date")
    merged = pd.merge_asof(dated, per_day, left_on="date", right_on="filed", by="entity_id")
    merged = merged.sort_values(["entity_id", "date"]).reset_index(drop=True)
    merged.to_parquet(out_dir / "panel_features.parquet", index=False)

    summary = {
        "tokenizer_path": _TOKENIZER_PATH,
        "filings": len(filings),
        "empty_sections": int((words == 0).sum()),
        "too_short_to_score": int(((words > 0) & ~enough).sum()),
        "without_filing_date": int((enough & undated).sum()),
        "scored": len(docs),
        "median_words": float(scored["token_count"].median()),
        "corpus_vocab_size": len(seen_in),
        "top_tfidf_terms": [t for t, _ in totals.most_common(10)],
        "mean_sentiment_without_negation": round(float(before.mean()), 6),
        "mean_sentiment_with_negation": round(float(after.mean()), 6),
        "sign_flip_count": int(((before > 0) & (after < 0) | (before < 0) & (after > 0)).sum()),
        "panel_rows_with_text": int(merged["filed"].notna().sum()),
        "panel_rows_if_dates_had_to_match": int((merged["filed"] == merged["date"]).sum()),
    }
    (out_dir / "text_features.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
