"""Offline, deterministic tests for the deep retrieval module.

Public seam: rank(query, tier, top_k) in embed_playground.eval owns corpus
loading, index construction, dense-tier availability and the hybrid
fallback policy. Tests inject an in-memory dense adapter through the module
seam (set_dense_adapter) instead of monkeypatching the CLI (_dense /
DenseBackend).
"""

from __future__ import annotations

import json

import pytest

from embed_playground.backends import evaluate as backends_evaluate
from embed_playground.backends import load_corpus as backends_load_corpus
from embed_playground.backends import load_queries as backends_load_queries
from embed_playground.core import TfidfIndex, rank_by_score, rrf_score, tokenize
from embed_playground.eval import (
    dense_available,
    rank,
    set_dense_adapter,
)

CORPUS = backends_load_corpus()
INDEX = TfidfIndex(CORPUS)
QUERIES = backends_load_queries()

# ---------------------------------------------------------------------------
# tokenizer
# ---------------------------------------------------------------------------
def test_tokenize_basic():
    assert tokenize("Flash loans! ERC-20, don't.") == ["flash", "loans", "erc-20", "don't"]


def test_tokenize_strips_stopwords():
    assert tokenize("this is the way to do it") == ["this", "way", "do"]


def test_tokenize_empty():
    assert tokenize("!!! ...") == []


# ---------------------------------------------------------------------------
# corpus
# ---------------------------------------------------------------------------
def test_corpus_schema():
    assert len(CORPUS) == 36
    ids = [d.id for d in CORPUS]
    assert len(set(ids)) == len(ids)
    cats = sorted({d.category for d in CORPUS})
    assert cats == ["defi", "layer2", "mev", "nft", "security", "wallets"]
    assert all(d.title and d.text for d in CORPUS)


def test_corpus_stats_golden():
    assert INDEX.stats() == {"docs": 36, "terms": 972}


def test_queries_schema():
    assert len(QUERIES) == 16
    known = {d.id for d in CORPUS}
    ids = [q.id for q in QUERIES]
    assert len(set(ids)) == len(ids)
    for q in QUERIES:
        assert all(r in known for r in q.relevant)
        assert q.intent in {"definitional", "paraphrase", "cross-context"}


# ---------------------------------------------------------------------------
# lexical tier - through the DEEP interface (owns corpus + index)
# ---------------------------------------------------------------------------
def test_rank_owns_corpus_and_index_for_lexical():
    # rank() owns loading and index construction: nothing is handed in.
    results = rank("flash loan mechanics", "lexical", top_k=3)
    assert [d.id for d, _ in results] == ["d02", "d15", "d01"]


def test_rank_lexical_matches_index_search():
    assert [d.id for d, _ in rank("flash loan mechanics", "lexical", top_k=3)] == [
        d.id for d, _ in INDEX.search("flash loan mechanics", top_k=3)
    ]
    assert [d.id for d, _ in rank("flash loan mechanics", "lexical", top_k=5)] == [
        d.id for d, _ in INDEX.search("flash loan mechanics", top_k=5)
    ]


def test_rank_lexical_is_deterministic():
    assert [d.id for d, _ in rank("flash loan mechanics", "lexical", top_k=3)] == [
        d.id for d, _ in rank("flash loan mechanics", "lexical", top_k=3)
    ]


def test_rank_lexical_multisig_query():
    top = rank("startup treasury wallet with multiple signers", "lexical", top_k=3)
    assert top[0][0].id == "d21"


def test_rank_rare_term_outranks_common_term():
    common = INDEX.search("token token token token", top_k=1)
    rare = INDEX.search("flash flash flash flash", top_k=1)
    assert rare[0][1] > common[0][1]


def test_rank_empty_query_returns_empty():
    assert rank("!!! ...", "lexical", top_k=5) == []


# ---------------------------------------------------------------------------
# hybrid fallback policy - dense tier unavailable
# ---------------------------------------------------------------------------
def test_rank_hybrid_falls_back_to_lexical_when_dense_unavailable():
    # No adapter and no sentence-transformers in this environment:
    # the deep module decides dense is unavailable.
    assert dense_available() is False
    lex = [d.id for d, _ in INDEX.search("flash loan mechanics", top_k=5)]
    hyb = [d.id for d, _ in rank("flash loan mechanics", "hybrid", top_k=5)]
    assert hyb == lex


def test_rank_hybrid_equals_lexical_when_dense_gone():
    # Single-list RRF is an identity fusion: the hybrid must rank exactly
    # like the lexical tier, with no phantom docs floating to the top.
    lex = [d.id for d, _ in INDEX.search("flash loan mechanics", top_k=5)]
    hyb = [d.id for d, _ in rank("flash loan mechanics", "hybrid", top_k=5)]
    assert hyb == lex


def test_rank_raises_on_dense_tier_without_backend():
    assert dense_available() is False
    with pytest.raises(RuntimeError):
        rank("flash loan mechanics", "dense")


def test_rank_unknown_tier():
    with pytest.raises(ValueError, match="unknown tier"):
        rank("bad-tier", "why would you ask")


# ---------------------------------------------------------------------------
# dense-tier availability seam
# ---------------------------------------------------------------------------
class _InMemoryAdapter:
    """Deterministic in-memory dense adapter: returns the docs it is given."""

    def search(self, query, docs, top_k=50):
        return [(d, 1.0) for d in docs[:top_k]]


def test_dense_available_decides_without_adapter():
    # sentence_transformers is not installed in this environment.
    assert dense_available() is False


def test_dense_available_uses_injected_adapter():
    set_dense_adapter(_InMemoryAdapter())
    try:
        assert dense_available() is True
    finally:
        set_dense_adapter(None)


def test_rank_dense_uses_injected_adapter():
    set_dense_adapter(_InMemoryAdapter())
    try:
        results = rank("flash loan mechanics", "dense", top_k=3)
        # The adapter governs: corpus order (d01, d02, d03), not lexical.
        assert [d.id for d, _ in results] == ["d01", "d02", "d03"]
        assert dense_available() is True
    finally:
        set_dense_adapter(None)


def test_rank_hybrid_uses_injector_not_fallback():
    set_dense_adapter(_InMemoryAdapter())
    try:
        hyb = [d.id for d, _ in rank("flash loan mechanics", "hybrid", top_k=5)]
        lex = [d.id for d, _ in INDEX.search("flash loan mechanics", top_k=5)]
        # With the adapter, dense drove the fusion: hybrid must no longer
        # collapse onto the lexical order.
        assert hyb != lex
    finally:
        set_dense_adapter(None)


# ---------------------------------------------------------------------------
# RRF / rank_by_score (core utilities)
# ---------------------------------------------------------------------------
def test_rrf_scores_golden():
    fused = rrf_score([["a", "b", "c"], ["b", "a", "c"]])
    k = 60
    assert fused["a"] == pytest.approx(1 / (k + 1) + 1 / (k + 2), abs=1e-9)
    assert fused["b"] == pytest.approx(1 / (k + 2) + 1 / (k + 1), abs=1e-9)
    assert fused["c"] == pytest.approx(2 / (k + 3), abs=1e-9)


def test_rrf_single_list_is_identity_ranking():
    fused = rrf_score([["d02", "d01", "d03"]])
    ranked = [doc_id for doc_id, _ in sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))]
    assert ranked == ["d02", "d01", "d03"]


def test_rank_by_score_ties_break_by_doc_id():
    docs = {d.id: d for d in CORPUS}
    scores = {d.id: 0.5 for d in CORPUS[:5]}
    ranked = rank_by_score(scores, docs)
    assert [d.id for d, _ in ranked] == sorted(scores)


# ---------------------------------------------------------------------------
# benchmark (unchanged behaviour, deep entry point)
# ---------------------------------------------------------------------------
def test_eval_lexical_golden():
    m = backends_evaluate("lexical", INDEX)
    assert m.recall_at_5 == pytest.approx(0.75, abs=1e-9)  # 12/16
    assert m.mrr == pytest.approx(0.625, abs=1e-9)
    misses = {p["id"] for p in m.per_query if p["hit@5"] == 0}
    assert misses == {"q02", "q06", "q07", "q14"}


def test_eval_hybrid_without_dense_falls_back_to_lexical():
    m_lex = backends_evaluate("lexical", INDEX)
    m_hyb = backends_evaluate("hybrid", INDEX, dense=None)
    assert m_hyb.recall_at_5 == m_lex.recall_at_5
    assert m_hyb.mrr == m_lex.mrr


def test_eval_metrics_as_dict_shape():
    m = backends_evaluate("lexical", INDEX)
    d = m.as_dict()
    assert d["tier"] == "lexical" and d["queries"] == 16
    assert "recall@5" in d and "mrr" in d


# ---------------------------------------------------------------------------
# CLI cross the seam (no monkeypatching of cli._dense / cli.DenseBackend)
# ---------------------------------------------------------------------------
def test_cli_search(capsys):
    from embed_playground.cli import main

    assert main(["search", "flash loan", "mechanics"]) == 0
    out = capsys.readouterr().out
    assert "d02" in out and "tier: lexical" in out


def test_cli_corpus(capsys):
    from embed_playground.cli import main

    assert main(["corpus"]) == 0
    out = capsys.readouterr().out
    assert "docs: 36" in out and "benchmark queries: 16" in out


def test_cli_eval(capsys):
    from embed_playground.cli import main

    assert main(["eval", "--tier", "lexical"]) == 0
    out = capsys.readouterr().out
    assert "recall@5: 75.0%" in out and "mrr:" in out


def test_cli_eval_json(capsys):
    from embed_playground.cli import main

    assert main(["eval", "--tier", "lexical", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["recall@5"] == pytest.approx(0.75, abs=1e-6)


def test_cli_search_dense_unavailable(capsys):
    # Dense tier unavailable: the deep module decided, so rank() raises and
    # the CLI exits 2. No monkeypatching of cli._dense / cli.DenseBackend.
    from embed_playground.cli import main

    assert main(["search", "flash loan", "--tier", "dense"]) == 2
    assert "dense" in capsys.readouterr().err


def test_cli_compare_falls_back_without_dense(capsys):
    # Dense unavailable: the deep module's hybrid fallback keeps lexical vs
    # hybrid (lexical-only) side by side.
    from embed_playground.cli import main

    assert main(["compare", "flash loan"]) == 0
    err = capsys.readouterr().err
    assert "dense" in err and "lexical vs hybrid" in err


def test_cli_compare_degrades_when_dense_fails_at_search(capsys):
    # Adapter reports dense as available (import succeeds) but search raises
    # RuntimeError. The CLI must degrade gracefully: exit 0, no exception, and
    # the failing dense backend must never be re-invoked for the fallback's
    # hybrid tier (pure lexical-only hybrid).
    from embed_playground.cli import main
    from embed_playground.eval import set_dense_adapter

    class FailingSearchAdapter:
        def search(self, query, docs, top_k=50):
            raise RuntimeError("adapter search failed")

    # FailingSearchAdapter is not a DenseBackend; allowed here because tests
    # inject a dummy adapter through the public seam.
    set_dense_adapter(FailingSearchAdapter())  # type: ignore[arg-type]
    try:
        assert main(["compare", "flash loan"]) == 0
        err = capsys.readouterr().err
        assert "dense" in err and "lexical vs hybrid" in err
    finally:
        set_dense_adapter(None)


def test_rank_hybrid_lexical_only_with_allow_dense_false():
    # Public seam: allow_dense=False forces the dense tier off, so hybrid
    # returns lexical-only results even when a dense adapter is installed.
    index = TfidfIndex(backends_load_corpus())

    class FailingSearchAdapter:
        def search(self, query, docs, top_k=50):
            raise RuntimeError("adapter search failed")

    # FailingSearchAdapter is not a DenseBackend; allowed here because tests
    # inject a dummy adapter through the public seam.
    set_dense_adapter(FailingSearchAdapter())  # type: ignore[arg-type]
    try:
        lex = [d.id for d, _ in index.search("flash loan mechanics", top_k=5)]
        hyb = [d.id for d, _ in rank("flash loan mechanics", "hybrid", top_k=5, allow_dense=False)]
        assert hyb == lex
    finally:
        set_dense_adapter(None)


def test_cli_empty_query_message(capsys):
    from embed_playground.cli import main

    assert main(["search", "!!!", "..."]) == 0
    assert "no results" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Regression: a broken sentence-transformers install must never raise; lexical
# search must work and dense tiers must degrade gracefully (no traceback).
# ---------------------------------------------------------------------------


class _FailingSentenceTransformersFinder:
    """Meta-path finder that makes `import sentence_transformers` raise OSError."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "sentence_transformers":
            raise OSError("missing native shared library (broken install)")


def test_broken_dense_install_lexical_works_and_dense_degrades():
    # Inject a meta-path finder that raises OSError whenever sentence_transformers
    # is imported, then assert at the public seam (rank()) that lexical search
    # still works and dense tiers degrade gracefully.
    import sys

    original_meta_path = sys.meta_path
    finder = _FailingSentenceTransformersFinder()
    sys.meta_path.insert(0, finder)
    try:
        # sentence_transformers is "broken": import must not succeed.
        assert dense_available() is False

        # Lexical search works with zero optional dependencies.
        results = rank("flash loan mechanics", "lexical", top_k=3)
        assert [d.id for d, _ in results] == ["d02", "d15", "d01"]

        # Dense tier degrades gracefully: clean RuntimeError, no traceback.
        with pytest.raises(RuntimeError, match="dense tier not available"):
            rank("flash loan mechanics", "dense")

        # Hybrid falls back to lexical-only RRF (no traceback).
        hyb = rank("flash loan mechanics", "hybrid", top_k=5)
        assert [
            d.id for d, _ in hyb
        ] == [d.id for d, _ in INDEX.search("flash loan mechanics", top_k=5)]
    finally:
        sys.meta_path = original_meta_path
