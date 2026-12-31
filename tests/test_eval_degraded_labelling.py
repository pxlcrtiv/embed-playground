"""TDD: evaluate() owns tier provisioning and labels a degraded fallback.

Regression: `embed-playground eval --tier hybrid` without sentence-transformers
printed the same numbers as --tier lexical, exited 0 and stayed unlabelled,
while compare() in the same module called that identical fallback
"degraded — lexical-only RRF, not a fusion".
"""

from __future__ import annotations

import inspect
import json

import pytest

from embed_playground.eval import (
    HYBRID_DEGRADED_REASON,
    STATUS_DEGRADED,
    STATUS_ERRORED,
    STATUS_OK,
    evaluate,
    set_dense_adapter,
)

# Known literals for the bundled benchmark (see test_eval_lexical_golden):
# lexical scores 12/16 with MRR 0.625 and misses exactly q02/q06/q07/q14.
LEXICAL_RECALL = 0.75
LEXICAL_MRR = 0.625
LEXICAL_MISSES = {"q02", "q06", "q07", "q14"}
# The wording compare() uses for the same lexical-only fallback.
DEGRADED_REASON = "dense unavailable; lexical-only RRF, not a fusion"


def _misses(metrics):
    return {p["id"] for p in metrics.per_query if p["hit@5"] == 0}


class _FixedOrderAdapter:
    """In-memory dense adapter: returns the corpus in its own order."""

    def search(self, query, docs, top_k=50):
        return [(d, 1.0) for d in docs[:top_k]]


# ---------------------------------------------------------------------------
# evaluate() owns provisioning: no index/dense arguments, status+reason
# ---------------------------------------------------------------------------

def test_evaluate_takes_only_the_tier():
    # The old harness took (tier, index, dense) and made callers re-decide
    # provisioning; the deep evaluate() owns both.
    assert list(inspect.signature(evaluate).parameters) == ["tier"]


def test_evaluate_lexical_is_ok_with_known_numbers():
    m = evaluate("lexical")
    assert m.tier == "lexical"
    assert m.queries == 16
    assert m.status == STATUS_OK
    assert m.reason == ""
    assert m.recall_at_5 == pytest.approx(LEXICAL_RECALL)
    assert m.mrr == pytest.approx(LEXICAL_MRR)
    assert _misses(m) == LEXICAL_MISSES


def test_evaluate_hybrid_without_dense_is_degraded_not_silently_identical():
    # No sentence-transformers here, so the deep module decides dense is gone.
    m = evaluate("hybrid")
    assert m.tier == "hybrid"
    assert m.queries == 16
    assert m.status == STATUS_DEGRADED
    # Same wording compare() reports for the identical fallback, not a fresh phrasing.
    assert m.reason == DEGRADED_REASON == HYBRID_DEGRADED_REASON
    # The numbers are the known lexical-only fallback, not a fusion.
    assert m.recall_at_5 == pytest.approx(LEXICAL_RECALL)
    assert m.mrr == pytest.approx(LEXICAL_MRR)
    assert _misses(m) == LEXICAL_MISSES


def test_evaluate_dense_unavailable_is_errored_not_a_zero_score():
    m = evaluate("dense")
    assert m.status == STATUS_ERRORED
    assert m.reason.startswith("dense unavailable")
    assert m.per_query == []


def test_evaluate_adapter_failure_is_errored_not_a_traceback():
    class FailingAdapter:
        def search(self, query, docs, top_k=50):
            raise RuntimeError("adapter search failed")

    set_dense_adapter(FailingAdapter())  # type: ignore[arg-type]
    try:
        m = evaluate("dense")
        assert m.status == STATUS_ERRORED
        assert "adapter search failed" in m.reason
        assert m.per_query == []
        # compare() reports the same failure for hybrid, so evaluate must too.
        hyb = evaluate("hybrid")
        assert hyb.status == STATUS_ERRORED
        assert "adapter search failed" in hyb.reason
    finally:
        set_dense_adapter(None)


def test_evaluate_lexical_needs_no_dense_even_if_it_is_broken():
    # A broken optional dependency must not be able to fail a lexical benchmark.
    class FailingAdapter:
        def search(self, query, docs, top_k=50):
            raise RuntimeError("adapter search failed")

    set_dense_adapter(FailingAdapter())  # type: ignore[arg-type]
    try:
        m = evaluate("lexical")
        assert m.status == STATUS_OK
        assert m.recall_at_5 == pytest.approx(LEXICAL_RECALL)
        assert m.mrr == pytest.approx(LEXICAL_MRR)
    finally:
        set_dense_adapter(None)


def test_evaluate_provisions_dense_when_the_tier_needs_it():
    set_dense_adapter(_FixedOrderAdapter())
    try:
        dense = evaluate("dense")
        hybrid = evaluate("hybrid")
        # With an adapter available, neither tier degrades; the adapter drove
        # dense, so its hits are not the lexical-only pattern.
        assert dense.status == STATUS_OK and dense.reason == ""
        assert hybrid.status == STATUS_OK and hybrid.reason == ""
        lexical = evaluate("lexical")
        assert any(
            a["hit@5"] != b["hit@5"]
            for a, b in zip(dense.per_query, lexical.per_query)
        )
    finally:
        set_dense_adapter(None)


# ---------------------------------------------------------------------------
# CLI: the reported bug — hybrid must not print unlabelled lexical numbers
# ---------------------------------------------------------------------------

def test_cli_eval_hybrid_labels_degraded_fallback(capsys):
    from embed_playground.cli import main

    # A degraded run is not a success: exit non-zero so CI cannot treat a
    # lexical-only result as a finished hybrid benchmark.
    assert main(["eval", "--tier", "hybrid"]) == 1
    out = capsys.readouterr().out
    assert "tier: hybrid" in out
    assert "status: degraded" in out
    assert DEGRADED_REASON in out
    # The numbers are the known lexical-only fallback and are still visible,
    # but they are labelled instead of being passed off as a fusion.
    assert "recall@5: 75.0% (12/16)" in out
    assert "mrr:      0.625" in out


def test_cli_eval_lexical_is_ok_and_unlabelled_degradation(capsys):
    from embed_playground.cli import main

    assert main(["eval", "--tier", "lexical"]) == 0
    out = capsys.readouterr().out
    assert "recall@5: 75.0% (12/16)" in out
    assert "mrr:      0.625" in out
    assert "degraded" not in out


def test_cli_eval_dense_unavailable_is_error_not_zero(capsys):
    from embed_playground.cli import main

    assert main(["eval", "--tier", "dense"]) == 2
    captured = capsys.readouterr()
    # Errors go to stderr; stdout carries no fake metrics.
    assert "status: errored" in captured.err
    assert "dense unavailable" in captured.err
    assert "recall@5:" not in captured.out


def test_cli_eval_hybrid_json_carries_status_and_reason(capsys):
    from embed_playground.cli import main

    assert main(["eval", "--tier", "hybrid", "--format", "json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["tier"] == "hybrid"
    assert payload["status"] == "degraded"
    assert payload["reason"] == DEGRADED_REASON
    assert payload["recall@5"] == pytest.approx(LEXICAL_RECALL, abs=1e-6)