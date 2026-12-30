import csv
import json
from pathlib import Path
from typing import Any


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return value


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
    fieldnames: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(
            {
                key: _csv_value(value)
                for key, value in row.items()
                if key in fieldnames
            }
            for row in rows
        )


def _retrieval_query_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for query in report.get("per_query", []):
        for retriever, result in query.get("retrievers", {}).items():
            row = {
                "id": query.get("id"),
                "answer_source": query.get("answer_source"),
                "retriever": retriever,
                "latency_seconds": result.get("latency_seconds"),
                "relevant_source_count": result.get("relevant_source_count"),
                "retrieved_source_ids": result.get("retrieved_source_ids", []),
                "error": result.get("error"),
            }
            for k, metrics in result.get("metrics_at_k", {}).items():
                for metric_name, value in metrics.items():
                    row[f"{metric_name}@{k}"] = value
            rows.append(row)
    return rows


def _retrieval_summary_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for retriever, summary in report.get("summary", {}).items():
        row = {
            "retriever": retriever,
            "evaluated_queries": summary.get("evaluated_queries"),
            "failures": summary.get("failures"),
            "mean_latency_seconds": summary.get("mean_latency_seconds"),
            "median_latency_seconds": summary.get("median_latency_seconds"),
        }
        for k, metrics in summary.get("metrics_at_k", {}).items():
            for metric_name, value in metrics.items():
                row[f"{metric_name}@{k}"] = value
        rows.append(row)
    return rows


def write_retrieval_csvs(
    report: dict[str, Any], json_path: Path
) -> list[Path]:
    stem = json_path.stem
    files = [
        (
            json_path.with_name(f"{stem}_per_query.csv"),
            _retrieval_query_rows(report),
            [
                "id",
                "answer_source",
                "retriever",
                "latency_seconds",
                "relevant_source_count",
                "retrieved_source_ids",
                *[
                    f"{metric}@{k}"
                    for k in report.get("ks", [])
                    for metric in ("recall", "mrr", "ndcg", "context_precision")
                ],
                "error",
            ],
        ),
        (
            json_path.with_name(f"{stem}_summary.csv"),
            _retrieval_summary_rows(report),
            None,
        ),
    ]
    for path, rows, fieldnames in files:
        write_csv(path, rows, fieldnames)
    return [path for path, _, _ in files]


def _assistant_query_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    fields = (
        "id",
        "answer_source",
        "expected_tools",
        "actual_tools",
        "tool_choice_accuracy",
        "evidence_sufficient",
        "evidence_hits",
        "retrieved_source_ids",
        "likely_abstained_by_heuristic",
        "gray_area_abstention_check",
        "abstained_when_evidence_missing",
        "tool_errors",
        "tool_latency_seconds",
        "total_latency_seconds",
        "model_latency_seconds",
        "model_call_count",
        "prompt_tokens",
        "completion_tokens",
        "token_usage_complete",
        "sql_answer_accuracy",
        "sql_gold_available",
        "estimated_cost",
        "failure",
        "answer_text",
    )
    return [
        {field: query.get(field) for field in fields if field in query}
        for query in report.get("per_query", [])
    ]


def _assistant_tool_call_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for query in report.get("per_query", []):
        for call_number, call in enumerate(query.get("tool_calls", []), start=1):
            rows.append(
                {
                    "id": query.get("id"),
                    "answer_source": query.get("answer_source"),
                    "call_number": call_number,
                    "tool": call.get("name"),
                    "latency_seconds": call.get("latency_seconds"),
                    "result_count": call.get("result_count"),
                    "error": call.get("error"),
                }
            )
    return rows


def _assistant_model_call_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for query in report.get("per_query", []):
        for call_number, call in enumerate(query.get("model_calls", []), start=1):
            rows.append(
                {
                    "id": query.get("id"),
                    "answer_source": query.get("answer_source"),
                    "call_number": call_number,
                    "phase": call.get("phase"),
                    "latency_seconds": call.get("latency_seconds"),
                    "prompt_tokens": call.get("prompt_tokens"),
                    "completion_tokens": call.get("completion_tokens"),
                    "error": call.get("error"),
                }
            )
    return rows


def _summary_rows(
    summary: dict[str, dict[str, Any]], dimension: str
) -> list[dict[str, Any]]:
    return [
        {dimension: name, **values}
        for name, values in summary.items()
    ]


def write_assistant_csvs(report: dict[str, Any], json_path: Path) -> list[Path]:
    stem = json_path.stem
    tables = [
        (
            f"{stem}_per_query.csv",
            _assistant_query_rows(report),
            None,
        ),
        (
            f"{stem}_tool_calls.csv",
            _assistant_tool_call_rows(report),
            [
                "id",
                "answer_source",
                "call_number",
                "tool",
                "latency_seconds",
                "result_count",
                "error",
            ],
        ),
        (
            f"{stem}_model_calls.csv",
            _assistant_model_call_rows(report),
            [
                "id",
                "answer_source",
                "call_number",
                "phase",
                "latency_seconds",
                "prompt_tokens",
                "completion_tokens",
                "error",
            ],
        ),
        (
            f"{stem}_by_answer_source.csv",
            _summary_rows(report.get("summary_by_answer_source", {}), "answer_source"),
            None,
        ),
        (
            f"{stem}_by_tool.csv",
            _summary_rows(report.get("summary_by_tool", {}), "tool"),
            None,
        ),
    ]
    paths = []
    for name, rows, fieldnames in tables:
        path = json_path.with_name(name)
        write_csv(path, rows, fieldnames)
        paths.append(path)
    return paths


def write_report_csvs(report: dict[str, Any], json_path: Path) -> list[Path]:
    if "summary_by_answer_source" in report:
        return write_assistant_csvs(report, json_path)
    if "summary" in report and "per_query" in report:
        return write_retrieval_csvs(report, json_path)
    raise ValueError(f"Unrecognized evaluation report format: {json_path}")
