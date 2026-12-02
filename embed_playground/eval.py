"""Retrieval evaluation.

Deep module: owns the retrieval pipeline behind one public seam.

Public interface (depth):
    EvalMetrics               - benchmark results (unchanged)
    rank(query, tier, top_k)  - the DEEP interface. It owns corpus loading,
                                index construction, dense-tier availability
                                detection and the hybrid fallback policy.
    dense_available()         - the single "is the dense tier available?"
                                decision (the module's seam).
    set_dense_adapter(adapter)
                                - module-level seam for tests: inject an
                                in-memory dense adapter instead of relying on
                                the optional sentence-transformers backend.

Locality: the "is the dense tier available?" decision used to leak across
cli.py (_dense), app.py (get_dense) and the ranker (rank_query checked the
backend itself). Every caller now crosses into this module; rank() makes the
decision itself. rank_query is kept as a thin backward-compatible wrapper.

Availability policy (degraded by default): the optional dense tier is only
provisioned when it is safe to do so. A broken or missing sentence-transformers
install must never raise: it degrades to "unavailable" and every tier that needs
it fails cleanly instead of crashing. Lexical search never touches the optional
dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from .core import Doc, TfidfIndex, rank_by_score, rrf_score
from .data import load_corpus, load_queries
from .dense import DenseBackend

__all__ = [
    "EvalMetrics",
    "dense_available",
    "evaluate",
    "index",
    "rank",
    "rank_query",
    "set_dense_adapter",
]


@dataclass
class EvalMetrics:
    tier: str
    queries: int
    recall_at_5: float
    mrr: float
    per_query: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "tier": self.tier,
            "queries": self.queries,
            "recall@5": round(self.recall_at_5, 4),
            "mrr": round(self.mrr, 4),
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
    if _DENSE_ADAPTER is not None:
        return True
    try:
        import sentence_transformers  # noqa: F401

        return True
    except (ImportError, OSError, RuntimeError):
        return False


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


def rank(query: str, tier: str, top_k: int = 50, allow_dense: bool = True) -> list[tuple[Doc, float]]:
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
        allow_dense: When False, forces the dense tier off so the hybrid tier
            degrades to lexical-only RRF (deterministic). The dense tier still
            raises RuntimeError when the dense backend is unavailable.
            Default True.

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
        # Force the dense tier off: hybrid degrades to lexical-only RRF,
        # dense still raises RuntimeError (unavailable). This small public
        # capability is the seam the CLI's degenerate compare path crosses
        # instead of reaching into _rank_impl directly, and it keeps the
        # failing dense backend out of the fallback's second rank() call.
        return _rank_impl(query, tier, index, None, top_k)
    dense = dense_backend()
    return _rank_impl(query, tier, index, dense, top_k)


def evaluate(
    tier: str, index: TfidfIndex, dense: DenseBackend | None = None
) -> EvalMetrics:
    """Recall@5 and MRR over the bundled benchmark for one tier.

    The evaluation still takes the index and the dense backend from the
    caller (it is the benchmark harness, not the search entry point); the
    search entry point that decides availability is rank().
    """
    queries = load_queries()
    per: list[dict] = []
    tp = 0.0
    rr_sum = 0.0
    for q in queries:
        ranked = rank_query(tier, index, dense, q.query, top_k=50)
        ranked_ids = [d.id for d, _ in ranked]
        hits = [i for i, doc_id in enumerate(ranked_ids) if doc_id in q.relevant and i < 5]
        hit = 1 if hits else 0
        tp += hit
        rr = 1.0 / (hits[0] + 1) if hits else 0.0
        rr_sum += rr
        per.append({"id": q.id, "intent": q.intent, "hit@5": hit, "rr": round(rr, 4)})
    n = len(queries)
    return EvalMetrics(
        tier=tier,
        queries=n,
        recall_at_5=tp / n,
        mrr=rr_sum / n,
        per_query=per,
    )
