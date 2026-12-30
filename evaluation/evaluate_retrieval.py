import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Callable

from config import DATA_DIR
from evaluation.common import (
    canonical_source_ids,
    expected_retrieval_references,
    load_cases,
    retrieval_metrics,
)
from evaluation.reporting import write_retrieval_csvs
from kb_search.hybrid_search import hybrid_search as search_kb
from ticket_search.hybrid_search import hybrid_search as search_tickets


SEARCHERS: dict[str, Callable[..., list]] = {
    "kb_search": search_kb,
    "ticket_search": search_tickets,
}


def evaluate(cases: list[dict[str, str]], ks: list[int]) -> dict:
    if not ks or any(k < 1 or k > 20 for k in ks):
        raise ValueError("Provide k values between 1 and 20.")
    max_k = max(ks)
    per_query = []
    metric_values: dict[str, dict[int, dict[str, list[float]]]] = {
        tool: {
            k: {
                name: []
                for name in ("recall", "mrr", "ndcg", "context_precision")
            }
            for k in ks
        }
        for tool in SEARCHERS
    }
    latency_values: dict[str, list[float]] = {tool: [] for tool in SEARCHERS}
    failures: dict[str, int] = {tool: 0 for tool in SEARCHERS}

    for case in cases:
        expected = {}
        for tool_name in SEARCHERS:
            relevant = expected_retrieval_references(case, tool_name)
            if relevant:
                expected[tool_name] = relevant

        query_record = {
            "id": case["id"],
            "answer_source": case["answer_source"],
            "retrievers": {},
        }
        for tool_name, relevant_ids in expected.items():
            started = perf_counter()
            try:
                results = SEARCHERS[tool_name](case["query"], k=max_k)
                retrieved_ids = canonical_source_ids(tool_name, results)
                elapsed = perf_counter() - started
                latency_values[tool_name].append(elapsed)
                retriever_record = {
                    "latency_seconds": elapsed,
                    "relevant_source_count": len(relevant_ids),
                    "retrieved_source_ids": retrieved_ids,
                    "metrics_at_k": {},
                }
                for k in ks:
                    values = retrieval_metrics(retrieved_ids, relevant_ids, k)
                    retriever_record["metrics_at_k"][str(k)] = values
                    for metric_name, value in values.items():
                        metric_values[tool_name][k][metric_name].append(value)
            except Exception as exc:
                elapsed = perf_counter() - started
                failures[tool_name] += 1
                latency_values[tool_name].append(elapsed)
                retriever_record = {
                    "latency_seconds": elapsed,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            query_record["retrievers"][tool_name] = retriever_record
        per_query.append(query_record)

    summary = {}
    for tool_name in SEARCHERS:
        summary[tool_name] = {
            "evaluated_queries": len(metric_values[tool_name][ks[0]]["recall"]),
            "failures": failures[tool_name],
            "mean_latency_seconds": _mean(latency_values[tool_name]),
            "median_latency_seconds": (
                statistics.median(latency_values[tool_name])
                if latency_values[tool_name]
                else None
            ),
            "metrics_at_k": {
                str(k): {
                    metric_name: _mean(values)
                    for metric_name, values in metric_values[tool_name][k].items()
                }
                for k in ks
            },
        }

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "case_count": len(cases),
        "ks": ks,
        "summary": summary,
        "per_query": per_query,
    }


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _parse_ks(value: str) -> list[int]:
    try:
        ks = sorted({int(item.strip()) for item in value.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("k values must be comma-separated integers.") from exc
    if not ks or any(k < 1 or k > 20 for k in ks):
        raise argparse.ArgumentTypeError("Each k must be between 1 and 20.")
    return ks


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate KB and ticket retrieval against labeled source references."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "user_query_routing_200.csv",
    )
    parser.add_argument("--ks", type=_parse_ks, default=_parse_ks("1,3,5,10"))
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "reports" / "retrieval_latest.json",
    )
    args = parser.parse_args()

    cases = load_cases(args.input)
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be greater than zero.")
        cases = cases[: args.limit]
    report = evaluate(cases, args.ks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_paths = write_retrieval_csvs(report, args.output)
    print(json.dumps(report["summary"], indent=2))
    print(f"\nFull report: {args.output}")
    print("CSV reports:")
    for path in csv_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
