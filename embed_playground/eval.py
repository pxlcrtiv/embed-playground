"""Retrieval evaluation.

Deep module: owns the retrieval pipeline behind one public seam.

Public interface (depth):
    EvalMetrics               - benchmark results (unchanged)
    rank(query, tier, top_k)  - the DEEP single-query interface. It owns corpus
                                loading, index construction, dense-tier
                                availability detection and the hybrid fallback
                                policy.
    compare(query, top_k)     - the multi-tier interface. Runs every tier
                                independently and returns one TierResult per
                                tier with status/reason, so a fallback is
                                labelled instead of looking like a fusion.
                                This replaces the CLI's nested retry loop.
    evaluate(tier)          - the benchmark interface. Owns the same tier
                                provisioning (cached index, dense backend once
                                per process) as rank()/compare() and returns
                                EvalMetrics carrying the tier status/reason, so
                                a degraded hybrid says so instead of printing
                                numbers that look like a fusion.
    dense_available()         - the single "is the dense tier available?"
                                decision (the module's seam).
    set_dense_adapter(adapter)
                                - module-level seam for tests: inject an
                                in-memory dense adapter instead of relying on
                                the optional sentence-transformers backend.

Locality: the "is the dense tier available?" decision used to leak across
cli.py (_dense), app.py (get_dense) and the ranker (rank_query checked the
backend itself). Every caller now crosses into this module; rank() makes the
decision itself and compare() owns the multi-tier policy. rank_query is kept
as a thin backward-compatible wrapper.

Availability policy (degraded by default): the optional dense tier is only
provisioned when it is safe to do so. A broken or missing sentence-transformers
install must never raise: it degrades to "unavailable" and every tier that needs
it fails cleanly instead of crashing. Lexical search never touches the optional
dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

from .core import Doc, TfidfIndex, rank_by_score, rrf_score
from .data import load_corpus, load_queries
from .dense import DenseBackend

__all__ = [
    "HYBRID_DEGRADED_REASON",
    "STATUS_DEGRADED",
    "STATUS_ERRORED",
    "STATUS_OK",
    "TIERS",
    "EvalMetrics",
    "TierResult",
    "compare",
    "compare_exit_code",
    "dense_available",
    "evaluate",
    "index",
    "rank",
    "rank_query",
    "set_dense_adapter",
]

TierStatus = Literal["ok", "degraded", "errored"]

STATUS_OK: TierStatus = "ok"
STATUS_DEGRADED: TierStatus = "degraded"
STATUS_ERRORED: TierStatus = "errored"

# The one tier list: the CLI, the comparison routine and the renderer cannot
# disagree about which tiers exist or in what order they are reported.
TIERS: tuple[str, ...] = ("lexical", "dense", "hybrid")

# The one wording for the hybrid fallback, shared with compare(): a benchmark
# labelled hybrid that ran lexical-only must say exactly what compare() says.
HYBRID_DEGRADED_REASON = "dense unavailable; lexical-only RRF, not a fusion"


@dataclass(frozen=True)
class TierResult:
    """One tier of a comparison, with the status the CLI is allowed to show.

    status is STATUS_OK (ran as advertised), STATUS_DEGRADED (ran on a
    fallback and is not what it advertises) or STATUS_ERRORED (failed to
    run). reason explains every non-ok tier; results is empty for an
    unavailable dense tier and for a tier that errored.
    """

    tier: str
    status: TierStatus
    results: tuple[tuple[Doc, float], ...] = ()
    reason: str = ""


@dataclass
class EvalMetrics:
    tier: str
    queries: int
    recall_at_5: float
    mrr: float
    per_query: list[dict] = field(default_factory=list)
    # The status the CLI is allowed to show: STATUS_OK (ran as advertised),
    # STATUS_DEGRADED (ran on a fallback and is not what it advertises) or
    # STATUS_ERRORED (a required tier did not run, so no numbers exist).
    # reason explains every non-ok tier; it is empty when status is ok.
    status: TierStatus = STATUS_OK
    reason: str = ""

    def as_dict(self) -> dict:
        return {
            "tier": self.tier,
            "queries": self.queries,
            "recall@5": round(self.recall_at_5, 4),
            "mrr": round(self.mrr, 4),
            "status": self.status,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Module-level seam: the injection point for the dense tier.
# ---------------------------------------------------------------------------

_DENSE_ADAPTER: DenseBackend | None = None


def set_dense_adapter(adapter: DenseBackend | None) -> None:
    """Inject (or clear) an in-memory dense adapter under this module's control.

    Tests use this seam to make the deep module think the dense tier is
    available without installing the optional sentence-transformers dependency
    or monkeypatching the CLI (cli._dense / cli.DenseBackend).

    Clearing the cached dense backend keeps the seam honest: an adapter is only
    honoured for the test that installed it.
    """
    global _DENSE_ADAPTER
    _DENSE_ADAPTER = adapter
    _dense_backend.cache_clear()


@lru_cache(maxsize=1)
def index() -> TfidfIndex:
    """One TF-IDF index over the bundled corpus, shared by every rank() call.

    Public owner of the cached index: cli.py, app.py and rank() all consume
    this instead of constructing their own TfidfIndex(load_corpus()).
    """
    return TfidfIndex(load_corpus())


# Backward-compatible alias for callers (and tests) that used the private name.
_index = index


def _dense_status() -> tuple[bool, str]:
    """The availability decision, with the reason a reporting caller can show.

    Returns (available, reason). The reason is empty when available; when not,
    it carries the underlying error so a caller can phrase the tier-specific
    reason ("dense unavailable: ...").
    """
    if _DENSE_ADAPTER is not None:
        return True, ""
    try:
        import sentence_transformers  # noqa: F401

        return True, ""
    except (ImportError, OSError, RuntimeError) as exc:
        return False, str(exc) or type(exc).__name__


def dense_available() -> bool:
    """The single owner of the "is the dense tier available?" decision.

    Locality: cli.py (_dense) and app.py (get_dense) no longer make this call;
    they cross into this module and ask. An injected adapter takes precedence
    and reports "available". Without an adapter, availability is decided here
    from the optional dependency (sentence_transformers), which keeps the
    policy in exactly one place.

    Degraded: any exception from importing the optional dependency (ImportError,
    OSError from a missing native library, RuntimeError from a version conflict)
    means "unavailable". A broken install therefore degrades gracefully instead
    of propagating at module import time.

    The tuple covers the reported failure modes without a blind Exception
    handler (ruff BLE001).
    """
    return _dense_status()[0]


def dense_backend() -> DenseBackend | None:
    """Construct the dense backend for a run. Owned by this module.

    The module decides whether a dense backend is worth constructing (see
    dense_available); callers (cli.py, app.py) only read the decision. With
    an injected adapter the adapter is returned, so tests exercise the real
    fusion paths against a deterministic in-memory dense implementation.

    The result is cached (one backend per process): constructing the
    sentence-transformers backend loads the model. The cache is invalidated
    whenever an adapter is installed or cleared via set_dense_adapter.
    """
    return _dense_backend()


@lru_cache(maxsize=1)
def _dense_backend() -> DenseBackend | None:
    """Build (or return the cached) dense backend, or None when unavailable."""
    if _DENSE_ADAPTER is not None:
        return _DENSE_ADAPTER
    if not dense_available():
        return None
    return DenseBackend()


# ---------------------------------------------------------------------------
# Ranking: shallow legacy wrapper, then the deep interface, then the policy.
# ---------------------------------------------------------------------------


def _rank_impl(
    query: str,
    tier: str,
    index: TfidfIndex,
    dense: DenseBackend | None,
    top_k: int,
) -> list[tuple]:
    """Rank one query. The hybrid fallback policy lives here, owned by the
    deep module: a single-list RRF fusion is its own ranking, which is the
    deterministic lexical-only fallback when the dense tier is unavailable.

    Returns a list of (Doc, score) tuples, same shape as the old rank_query.
    """
    if tier == "lexical":
        return index.search(query, top_k=top_k)
    if tier == "dense":
        if dense is None:
            raise RuntimeError("dense tier not available (dense backend unavailable)")
        return dense.search(query, index.docs, top_k=top_k)
    if tier == "hybrid":
        lexical = [d.id for d, _ in index.search(query, top_k=50)]
        if dense is not None:
            dense_ranks = [d.id for d, _ in dense.search(query, index.docs, top_k=50)]
            fused = rrf_score([lexical, dense_ranks])
        else:
            fused = rrf_score([lexical])
        return rank_by_score(fused, {d.id: d for d in index.docs})[:top_k]
    raise ValueError(f"unknown tier: {tier}")


def rank_query(
    tier: str,
    index: TfidfIndex,
    dense: DenseBackend | None,
    query: str,
    top_k: int = 50,
) -> list[tuple[Doc, float]]:
    """Legacy shallow interface (kept for backward compatibility).

    The deep interface rank() owns this behaviour; callers that can cross the
    seam should use rank() instead.
    """
    return _rank_impl(query, tier, index, dense, top_k)


def rank(
    query: str, tier: str, top_k: int = 50, allow_dense: bool = True
) -> list[tuple[Doc, float]]:
    """DEEP interface: rank one query with the requested tier.

    Ownership (depth): this module loads the corpus (load_corpus) and constructs
    one shared TF-IDF index (cached), detects whether the dense tier is
    available (dense_available), and applies the hybrid fallback policy
    (_rank_impl). Lexical search is always self-contained: it never imports the
    optional dense backend and never constructs it, so a broken
    sentence-transformers install can never block lexical search. Dense and
    hybrid tiers reuse the same cached index, and only construct the dense
    backend once per process (the cached _dense_backend).

    The public seam for callers: rank(query, tier, top_k) -> list[(Doc, score)].

    Args:
        query: The search query.
        tier: One of "lexical", "dense", "hybrid".
        top_k: Maximum number of results to return.
        allow_dense: Low-level override. When False, forces the dense tier off so
            the hybrid tier degrades to lexical-only RRF (deterministic). The
            dense tier still raises RuntimeError when the dense backend is
            unavailable. compare() owns the multi-tier degradation policy and
            does not use this flag. Default True.

    Raises:
        RuntimeError: when the requested tier needs the dense tier and the
            dense tier is not available.
        ValueError: when tier is unknown.
    """
    index = _index()
    if tier == "lexical":
        # Lexical needs only the TF-IDF index. No optional dependency is
        # imported and no backend is constructed, so a broken sentence
        # transformers install can never raise here.
        return index.search(query, top_k=top_k)
    if not allow_dense:
        # Low-level override: force the dense tier off so a single query gets
        # lexical-only RRF. The multi-tier compare() owns the degradation
        # policy and passes the backend explicitly; it does not use this flag.
        return _rank_impl(query, tier, index, None, top_k)
    dense = dense_backend()
    return _rank_impl(query, tier, index, dense, top_k)


def compare(query: str, top_k: int = 5) -> list[TierResult]:
    """Run every tier for one query, independently, and report what happened.

    Ownership (depth): this is the multi-tier comparison the CLI used to own
    with three nested try/excepts and four rank() calls. Here the routine
    decides the dense backend once, runs each tier independently, and never
    lets one tier's failure change the tier set or abort the others. A tier
    that ran on a fallback is STATUS_DEGRADED with its reason; a tier that
    failed to run is STATUS_ERRORED. Only a true ok tier carries scores that
    mean what the tier name says.

    The renderer labels degraded/errored tiers instead of printing a number
    that looks like a fusion, and the CLI maps the worst tier to an exit code.

    Args:
        query: The search query.
        top_k: Maximum number of results per tier.

    Returns:
        One TierResult per tier in TIERS order.
    """
    index = _index()
    dense = dense_backend()
    dense_reason = ""
    if dense is None:
        _, dense_reason = _dense_status()

    results: list[TierResult] = []
    for tier in TIERS:
        if tier == "dense" and dense is None:
            results.append(
                TierResult(
                    tier,
                    STATUS_DEGRADED,
                    (),
                    f"dense unavailable: {dense_reason}",
                )
            )
            continue
        try:
            ranked = _rank_impl(query, tier, index, dense, top_k)
        except Exception as exc:  # noqa: BLE001 - one tier must not abort the comparison
            results.append(TierResult(tier, STATUS_ERRORED, (), str(exc)))
            continue
        if tier == "hybrid" and dense is None:
            results.append(
                TierResult(
                    tier,
                    STATUS_DEGRADED,
                    tuple(ranked),
                    HYBRID_DEGRADED_REASON,
                )
            )
        else:
            results.append(TierResult(tier, STATUS_OK, tuple(ranked)))
    return results


def compare_exit_code(results: list[TierResult]) -> int:
    """Exit status for a comparison: 0 unless a tier errored."""
    return 0 if all(r.status != STATUS_ERRORED for r in results) else 1


def evaluate(tier: str) -> EvalMetrics:
    """Recall@5 and MRR over the bundled benchmark for one tier.

    Ownership (depth): this is the benchmark harness, but it owns the same tier
    provisioning as rank()/compare(). It loads the shared cached index
    (index()) and provisions the dense backend once per process
    (dense_backend()) when the tier needs it; the lexical tier never touches
    the optional dependency, so a broken sentence-transformers install cannot
    turn a lexical benchmark into an error. The hybrid fallback wording is the
    one compare() reports, so the two seams cannot disagree about a fallback.

    Args:
        tier: One of "lexical", "dense", "hybrid".

    Returns:
        EvalMetrics carrying the benchmark numbers plus the tier status/reason:
        STATUS_OK when the tier ran as advertised; STATUS_DEGRADED for hybrid
        when dense is unavailable (the numbers are the lexical-only RRF
        fallback, not a fusion); STATUS_ERRORED when a required dense tier is
        unavailable or its search fails (no numbers were produced, so per_query
        is empty and the reason says why). It does not raise for an unavailable
        or failing dense tier; the caller decides the exit status.
    """
    if tier not in TIERS:
        raise ValueError(f"unknown tier: {tier}")

    queries = load_queries()
    index_ = index()
    dense = None
    dense_reason = ""
    if tier in ("dense", "hybrid"):
        try:
            dense = dense_backend()
        except Exception as exc:  # noqa: BLE001 - a provisioning failure is an errored tier
            dense_reason = str(exc) or type(exc).__name__
        if dense is None and not dense_reason:
            _, dense_reason = _dense_status()

    if tier == "dense" and dense is None:
        return EvalMetrics(
            tier=tier,
            queries=len(queries),
            recall_at_5=0.0,
            mrr=0.0,
            per_query=[],
            status=STATUS_ERRORED,
            reason=f"dense unavailable: {dense_reason}",
        )

    per: list[dict] = []
    tp = 0.0
    rr_sum = 0.0
    try:
        for q in queries:
            ranked = _rank_impl(q.query, tier, index_, dense, top_k=50)
            ranked_ids = [d.id for d, _ in ranked]
            hits = [i for i, doc_id in enumerate(ranked_ids) if doc_id in q.relevant and i < 5]
            hit = 1 if hits else 0
            tp += hit
            rr = 1.0 / (hits[0] + 1) if hits else 0.0
            rr_sum += rr
            per.append({"id": q.id, "intent": q.intent, "hit@5": hit, "rr": round(rr, 4)})
    except Exception as exc:  # noqa: BLE001 - a failed tier is reported, not raised
        return EvalMetrics(
            tier=tier,
            queries=len(queries),
            recall_at_5=0.0,
            mrr=0.0,
            per_query=[],
            status=STATUS_ERRORED,
            reason=str(exc) or type(exc).__name__,
        )
    n = len(queries)
    degraded = tier == "hybrid" and dense is None
    return EvalMetrics(
        tier=tier,
        queries=n,
        recall_at_5=tp / n,
        mrr=rr_sum / n,
        per_query=per,
        status=STATUS_DEGRADED if degraded else STATUS_OK,
        reason=HYBRID_DEGRADED_REASON if degraded else "",
    )
