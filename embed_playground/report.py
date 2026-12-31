"""Rendering: deterministic search tables and evaluation reports."""

from __future__ import annotations

import csv
import io
import json

from .core import Doc
from .eval import (
    STATUS_DEGRADED,
    STATUS_ERRORED,
    STATUS_OK,
    EvalMetrics,
    TierResult,
)


def render_results(query: str, tier: str, results: list[tuple[Doc, float]], top_k: int) -> str:
    """Stable, copy-pasteable result table."""
    lines = [
        f"query: {query!r}",
        f"tier: {tier}  top-k: {min(top_k, len(results))}",
        "",
    ]
    if not results:
        lines.append("(no results — query has no in-vocabulary terms for the lexical tier)")
        return "\n".join(lines)
    lines.append(f"{'rank':<5}{'doc':<6}{'score':<10}{'category':<10}title")
    for rank, (doc, score) in enumerate(results, start=1):
        lines.append(f"{rank:<5}{doc.id:<6}{score:<10.4f}{doc.category:<10}{doc.title}")
    return "\n".join(lines)


def render_snippet(doc: Doc, width: int = 110) -> str:
    text = doc.text.replace("\n", " ")
    return text if len(text) <= width else text[: width - 1] + "…"


def render_comparison(query: str, results: list[TierResult]) -> str:
    """Lexical vs dense vs hybrid side-by-side, labelling any non-ok tier.

    A degraded or errored tier is labelled with its reason and, where it
    produced a ranking, shows no score: a single-list RRF fallback must never
    look like a real fusion just because its numbers are printed.
    """
    out = [f"query: {query!r}", ""]
    for result in results:
        header = f"  [{result.tier}]"
        if result.status == STATUS_DEGRADED:
            header += f"  degraded — {result.reason}"
        elif result.status == STATUS_ERRORED:
            header += f"  errored — {result.reason}"
        out.append(header)
        if not result.results:
            out.append("    (no results)")
            out.append("")
            continue
        if result.status == STATUS_OK:
            for rank, (doc, score) in enumerate(result.results, start=1):
                out.append(f"    {rank}. {doc.id:<6} {score:<8.4f} {doc.category:<10} {doc.title}")
        else:
            for rank, (doc, _score) in enumerate(result.results, start=1):
                out.append(f"    {rank}. {doc.id:<6} {'—':<8} {doc.category:<10} {doc.title}")
        out.append("")
    return "\n".join(out).rstrip()


def render_eval(metrics: EvalMetrics, detail: bool = False) -> str:
    lines = [f"tier: {metrics.tier}"]
    if metrics.status != STATUS_OK:
        lines.append(f"status: {metrics.status}")
        lines.append(f"reason: {metrics.reason}")
    if metrics.status == STATUS_ERRORED:
        # A tier that did not run must not print a 0.0 score that looks like a
        # real (failed) result.
        return "\n".join(lines)
    lines.append(f"recall@5: {metrics.recall_at_5:.1%} ({round(metrics.recall_at_5 * metrics.queries)}/{metrics.queries})")
    lines.append(f"mrr:      {metrics.mrr:.3f}")
    if detail:
        lines.append("")
        lines.append("per-query (hit@5, reciprocal rank):")
        for q in metrics.per_query:
            lines.append(f"  {q['id']}  {q['intent']:<14} hit={q['hit@5']}  rr={q['rr']}")
    return "\n".join(lines)


def render_eval_csv(metrics: EvalMetrics) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["tier", "queries", "recall@5", "mrr", "status", "reason"])
    m = metrics.as_dict()
    writer.writerow(
        [
            m["tier"],
            m["queries"],
            m["recall@5"],
            m["mrr"],
            m["status"],
            m["reason"],
        ]
    )
    return buffer.getvalue()


def render_eval_json(metrics: EvalMetrics, detail: bool = False) -> str:
    payload = metrics.as_dict()
    if detail:
        payload["per_query"] = metrics.per_query
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"
