from pathlib import Path

from retail_ops_agents.evaluation.metrics import EvalResults

# (label, RunMetrics field, format) in the order the comparison is reported.
METRIC_ROWS = [
    ("Correctness", "correctness", "{:.2f}"),
    ("Groundedness", "groundedness", "{:.2f}"),
    ("Tool-call accuracy", "tool_call_accuracy", "{:.2f}"),
    ("Completion rate", "completion_rate", "{:.2f}"),
    ("p50 latency (ms)", "latency_p50_ms", "{:.0f}"),
    ("p95 latency (ms)", "latency_p95_ms", "{:.0f}"),
    ("Avg tokens per query", "avg_tokens", "{:.0f}"),
    ("Cost per query (USD)", "cost_per_query_usd", "{:.6f}"),
    ("Small-tier share of model calls", "small_tier_share", "{:.2f}"),
    ("Fallback share of model calls", "fallback_share", "{:.2f}"),
    ("Cache hit rate (replay pass)", "cache_hit_rate", "{:.2f}"),
    ("Turns that raised", "errors", "{:d}"),
    ("Cases without a judge score", "unjudged", "{:d}"),
]


def render_summary(results: EvalResults) -> str:
    """Render the routed-versus-baseline comparison as Markdown."""
    modes = list(results.runs)
    lines = [
        "# Evaluation summary",
        "",
        f"Generated {results.generated_at} over {results.case_count} golden cases per mode.",
        "",
        f"- Cost reduction, routed vs baseline: {results.cost_reduction_pct:.1f}%",
        f"- Correctness delta, routed minus baseline: {results.correctness_delta:+.2f}",
        "",
        "| Metric | " + " | ".join(modes) + " |",
        "| --- | " + " | ".join("---:" for _ in modes) + " |",
    ]
    for label, field, fmt in METRIC_ROWS:
        values = [fmt.format(getattr(results.runs[mode].metrics, field)) for mode in modes]
        lines.append(f"| {label} | " + " | ".join(values) + " |")

    categories = sorted(
        {name for run in results.runs.values() for name in run.metrics.correctness_by_category}
    )
    lines += [
        "",
        "## Correctness by category",
        "",
        "| Category | " + " | ".join(modes) + " |",
        "| --- | " + " | ".join("---:" for _ in modes) + " |",
    ]
    for category in categories:
        scores = [
            f"{results.runs[mode].metrics.correctness_by_category.get(category, 0.0):.2f}"
            for mode in modes
        ]
        lines.append(f"| {category} | " + " | ".join(scores) + " |")

    lines += ["", "## Models", ""]
    lines += [f"- {group}: {', '.join(models)}" for group, models in results.models.items()]
    lines += [
        "",
        "Cost is the list-price estimate from token counts; latency, tokens, and cost exclude",
        "turns that raised. Cache hit rate is measured by replaying the set after each run.",
        "",
    ]
    return "\n".join(lines)


def write_results(results: EvalResults, results_dir: Path) -> None:
    """Write eval_results.json and summary.md."""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "eval_results.json").write_text(
        results.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    (results_dir / "summary.md").write_text(render_summary(results), encoding="utf-8")
