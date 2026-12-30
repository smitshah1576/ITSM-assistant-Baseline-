import argparse
import json
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import main
from config import DATA_DIR, GROQ_MODEL
from evaluation.common import (
    EXPECTED_TOOLS,
    canonical_source_ids,
    expected_retrieval_references,
    load_cases,
    parse_sql_gold,
    sql_result_matches,
)
from evaluation.reporting import write_assistant_csvs
from text_to_sql import sql_generator


ABSTENTION_PHRASES = re.compile(
    r"\b(cannot determine|can't determine|unable to determine|"
    r"not enough (?:information|evidence)|insufficient (?:information|evidence)|"
    r"cannot verify|can't verify|cannot confirm|can't confirm|"
    r"no (?:relevant )?(?:source|evidence|information)|"
    r"not available in (?:the )?(?:available )?sources|"
    r"would need (?:more|additional)|need more information)\b",
    re.IGNORECASE,
)


class _TrackedCompletions:
    def __init__(self, completions: Any, calls: list[dict[str, Any]]) -> None:
        self._completions = completions
        self.calls = calls
        self.phase = "assistant"

    def create(self, *args: Any, **kwargs: Any) -> Any:
        started = perf_counter()
        record: dict[str, Any] = {"phase": self.phase}
        try:
            response = self._completions.create(*args, **kwargs)
        except Exception as exc:
            record.update(
                latency_seconds=perf_counter() - started,
                error=f"{type(exc).__name__}: {exc}",
            )
            self.calls.append(record)
            raise

        usage = getattr(response, "usage", None)
        record.update(
            latency_seconds=perf_counter() - started,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
        )
        self.calls.append(record)
        return response


class _TrackedGroqClient:
    def __init__(self, client: Any, calls: list[dict[str, Any]]) -> None:
        completions = _TrackedCompletions(client.chat.completions, calls)
        self.completions = completions
        self.chat = SimpleNamespace(completions=completions)


def _result_error(result: Any) -> str | None:
    if isinstance(result, dict) and result.get("error"):
        return str(result["error"])
    return None


def _result_count(result: Any) -> int | None:
    if isinstance(result, list):
        return len(result)
    if isinstance(result, dict) and isinstance(result.get("rows"), list):
        return len(result["rows"])
    return None


def _run_case(case: dict[str, str], include_answer: bool) -> dict[str, Any]:
    sql_gold = parse_sql_gold(case.get("expected_sql_result"))
    model_calls: list[dict[str, Any]] = []
    tool_calls: list[dict[str, Any]] = []
    retrieved: dict[str, list[str]] = {
        "kb_search": [],
        "ticket_search": [],
    }
    tool_latencies: dict[str, list[float]] = defaultdict(list)
    tool_errors: list[dict[str, str]] = []
    sql_accuracy_results: list[bool] = []
    messages = [
        {"role": "system", "content": main.SYSTEM_PROMPT},
        {"role": "user", "content": case["query"]},
    ]
    tracked_client = _TrackedGroqClient(main.get_groq_client(), model_calls)
    response_text = ""
    run_failure = None
    rounds = 0
    started = perf_counter()

    try:
        with (
            patch.object(main, "get_groq_client", return_value=tracked_client),
            patch.object(sql_generator, "get_groq_client", return_value=tracked_client),
        ):
            while True:
                tracked_client.completions.phase = "assistant"
                response = tracked_client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=messages,
                    tools=main.TOOLS,
                    tool_choice="auto",
                    temperature=0.1,
                    max_completion_tokens=1000,
                )
                message = response.choices[0].message
                messages.append(main._assistant_message(message))
                calls = message.tool_calls or []

                if not calls:
                    response_text = message.content or ""
                    break

                rounds += 1
                for call in calls:
                    tool_name = call.function.name
                    try:
                        arguments = json.loads(call.function.arguments)
                        if not isinstance(arguments, dict):
                            raise ValueError("Tool arguments must be a JSON object.")
                    except (json.JSONDecodeError, TypeError, ValueError) as exc:
                        result = {
                            "error": f"Invalid arguments for tool {tool_name}: {exc}"
                        }
                        elapsed = 0.0
                    else:
                        tool_started = perf_counter()
                        tracked_client.completions.phase = f"tool:{tool_name}"
                        result = main.execute_tool(tool_name, arguments)
                        elapsed = perf_counter() - tool_started

                    error = _result_error(result)
                    tool_calls.append(
                        {
                            "name": tool_name,
                            "latency_seconds": elapsed,
                            "error": error,
                            "result_count": _result_count(result),
                        }
                    )
                    if tool_name in retrieved:
                        retrieved[tool_name].extend(
                            canonical_source_ids(tool_name, result)
                        )
                    if error:
                        tool_errors.append({"tool": tool_name, "error": error})
                    if tool_name == "text_to_sql" and sql_gold is not None:
                        sql_accuracy_results.append(
                            bool(sql_result_matches(sql_gold, result))
                        )
                    tool_latencies[tool_name].append(elapsed)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": tool_name,
                            "content": json.dumps(
                                result, ensure_ascii=False, default=str
                            ),
                        }
                    )

                if rounds >= main.MAX_TOOL_ROUNDS:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "The tool-call limit for this turn has been reached. "
                                "Answer the original question using only the tool "
                                "results already collected. Do not request or assume "
                                "more tools. State clearly if the collected evidence "
                                "is insufficient."
                            ),
                        }
                    )
                    tracked_client.completions.phase = "assistant_final"
                    response = tracked_client.chat.completions.create(
                        model=GROQ_MODEL,
                        messages=messages,
                        tools=main.TOOLS,
                        tool_choice="none",
                        temperature=0.1,
                        max_completion_tokens=1000,
                    )
                    final_message = response.choices[0].message
                    if final_message.tool_calls:
                        raise RuntimeError(
                            "Groq returned tool calls after tool use was disabled."
                        )
                    if not final_message.content:
                        raise RuntimeError(
                            "Groq returned no answer after reaching the tool-call limit."
                        )
                    response_text = final_message.content
                    break
    except Exception as exc:
        run_failure = f"{type(exc).__name__}: {exc}"

    expected_tools = EXPECTED_TOOLS[case["answer_source"]]
    actual_tools = {call["name"] for call in tool_calls}
    tool_choice_accuracy = (
        actual_tools == expected_tools
        if not run_failure and case["answer_source"] != "gray_area"
        else None
    )
    expected_by_retriever = {
        tool_name: expected_retrieval_references(case, tool_name)
        for tool_name in ("kb_search", "ticket_search")
    }
    evidence_hits = {}
    for tool_name, relevant_ids in expected_by_retriever.items():
        if relevant_ids:
            evidence_hits[tool_name] = sorted(
                set(retrieved[tool_name]) & relevant_ids
            )

    if run_failure or case["answer_source"] == "gray_area":
        evidence_sufficient = None
    elif case["answer_source"] == "text_to_sql":
        sql_results = [
            call for call in tool_calls if call["name"] == "text_to_sql"
        ]
        evidence_sufficient = any(
            not call["error"] and call["result_count"] not in (None, 0)
            for call in sql_results
        )
    else:
        evidence_sufficient = all(evidence_hits.get(tool_name) for tool_name in expected_tools)

    likely_abstained = (
        bool(ABSTENTION_PHRASES.search(response_text))
        if not run_failure
        else None
    )
    token_records = [
        call
        for call in model_calls
        if call.get("prompt_tokens") is not None
        and call.get("completion_tokens") is not None
    ]
    token_usage_complete = bool(model_calls) and len(token_records) == len(model_calls)
    total_latency = perf_counter() - started

    record: dict[str, Any] = {
        "id": case["id"],
        "answer_source": case["answer_source"],
        "expected_tools": sorted(expected_tools),
        "actual_tools": sorted(actual_tools),
        "tool_choice_accuracy": tool_choice_accuracy,
        "evidence_sufficient": evidence_sufficient,
        "evidence_hits": evidence_hits,
        "retrieved_source_ids": {
            tool_name: list(dict.fromkeys(source_ids))
            for tool_name, source_ids in retrieved.items()
            if source_ids
        },
        "likely_abstained_by_heuristic": likely_abstained,
        "tool_errors": tool_errors,
        "tool_calls": tool_calls,
        "tool_latency_seconds": {
            tool_name: sum(values)
            for tool_name, values in tool_latencies.items()
        },
        "total_latency_seconds": total_latency,
        "model_latency_seconds": sum(
            call["latency_seconds"] for call in model_calls
        ),
        "model_call_count": len(model_calls),
        "prompt_tokens": (
            sum(call["prompt_tokens"] for call in token_records)
            if token_usage_complete
            else None
        ),
        "completion_tokens": (
            sum(call["completion_tokens"] for call in token_records)
            if token_usage_complete
            else None
        ),
        "token_usage_complete": token_usage_complete,
        "model_calls": model_calls,
        "failure": run_failure,
    }
    if case["answer_source"] == "text_to_sql":
        record["sql_answer_accuracy"] = (
            sql_accuracy_results[-1] if sql_gold is not None and sql_accuracy_results
            else False if sql_gold is not None
            else None
        )
        record["sql_gold_available"] = sql_gold is not None
    if case["answer_source"] == "gray_area":
        record["gray_area_abstention_check"] = likely_abstained
    elif evidence_sufficient is False:
        record["abstained_when_evidence_missing"] = likely_abstained
    if include_answer:
        record["answer_text"] = response_text
    return record


def _summarize(
    records: list[dict[str, Any]], has_pricing: bool
) -> tuple[dict[str, Any], dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    calls_by_tool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["answer_source"]].append(record)
        for tool_call in record.get("tool_calls", []):
            calls_by_tool[tool_call["name"]].append(tool_call)

    summary = {}
    for label, rows in grouped.items():
        choice_rows = [
            row
            for row in rows
            if row.get("tool_choice_accuracy") is not None
        ]
        evidence_rows = [
            row
            for row in rows
            if row.get("evidence_sufficient") is not None
        ]
        complete_token_rows = [
            row for row in rows if row["token_usage_complete"]
        ]
        latencies = [
            row["total_latency_seconds"]
            for row in rows
            if row.get("total_latency_seconds") is not None
        ]
        summary[label] = {
            "case_count": len(rows),
            "failure_count": sum(bool(row.get("failure")) for row in rows),
            "tool_choice_accuracy": _mean(
                [float(row["tool_choice_accuracy"]) for row in choice_rows]
            ),
            "evidence_sufficiency_rate": _mean(
                [float(row["evidence_sufficient"]) for row in evidence_rows]
            ),
            "gray_area_heuristic_abstention_rate": _mean(
                [
                    float(row["likely_abstained_by_heuristic"])
                    for row in rows
                    if row["answer_source"] == "gray_area"
                    and row.get("likely_abstained_by_heuristic") is not None
                ]
            ),
            "tool_error_count": sum(len(row["tool_errors"]) for row in rows),
            "mean_total_latency_seconds": _mean(latencies),
            "median_total_latency_seconds": _median(latencies),
            "mean_model_latency_seconds": _mean(
                [
                    row["model_latency_seconds"]
                    for row in rows
                    if row.get("model_latency_seconds") is not None
                ]
            ),
            "prompt_tokens": (
                sum(row["prompt_tokens"] for row in complete_token_rows)
                if len(complete_token_rows) == len(rows)
                else None
            ),
            "completion_tokens": (
                sum(row["completion_tokens"] for row in complete_token_rows)
                if len(complete_token_rows) == len(rows)
                else None
            ),
            "token_usage_complete_case_count": len(complete_token_rows),
            "sql_answer_accuracy": _mean(
                [
                    float(row["sql_answer_accuracy"])
                    for row in rows
                    if row.get("sql_answer_accuracy") is not None
                ]
            ),
            "sql_accuracy_scored_cases": sum(
                row.get("sql_answer_accuracy") is not None for row in rows
            ),
            "sql_accuracy_note": (
                "No expected SQL result values are present for these cases."
                if label == "text_to_sql"
                and not any(
                    row.get("sql_answer_accuracy") is not None for row in rows
                )
                else None
            ),
            "estimated_cost": (
                sum(row["estimated_cost"] for row in rows)
                if has_pricing
                and all(row.get("estimated_cost") is not None for row in rows)
                else None
            ),
        }

    tool_summary = {}
    for tool_name, calls in calls_by_tool.items():
        latencies = [call["latency_seconds"] for call in calls]
        tool_summary[tool_name] = {
            "call_count": len(calls),
            "error_count": sum(bool(call["error"]) for call in calls),
            "mean_latency_seconds": _mean(latencies),
            "median_latency_seconds": _median(latencies),
        }
    return summary, tool_summary


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def evaluate(
    cases: list[dict[str, str]],
    include_answer: bool = False,
    input_price_per_million: float | None = None,
    output_price_per_million: float | None = None,
) -> dict[str, Any]:
    records = []
    for case in cases:
        try:
            record = _run_case(case, include_answer)
        except Exception as exc:
            record = {
                "id": case["id"],
                "answer_source": case["answer_source"],
                "expected_tools": sorted(EXPECTED_TOOLS[case["answer_source"]]),
                "failure": f"{type(exc).__name__}: {exc}",
                "total_latency_seconds": None,
                "tool_errors": [],
                "tool_calls": [],
                "model_calls": [],
                "tool_choice_accuracy": None,
                "evidence_sufficient": None,
                "likely_abstained_by_heuristic": None,
                "model_latency_seconds": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "token_usage_complete": False,
            }
        if (
            input_price_per_million is not None
            and output_price_per_million is not None
            and record.get("prompt_tokens") is not None
            and record.get("completion_tokens") is not None
        ):
            record["estimated_cost"] = (
                record["prompt_tokens"] * input_price_per_million
                + record["completion_tokens"] * output_price_per_million
            ) / 1_000_000
        else:
            record["estimated_cost"] = None
        records.append(record)

    sql_scored = [
        row["sql_answer_accuracy"]
        for row in records
        if row.get("answer_source") == "text_to_sql"
        and row.get("sql_answer_accuracy") is not None
    ]
    summary_by_source, summary_by_tool = _summarize(
        records,
        input_price_per_million is not None
        and output_price_per_million is not None,
    )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": GROQ_MODEL,
        "case_count": len(cases),
        "pricing_per_million_tokens": {
            "input": input_price_per_million,
            "output": output_price_per_million,
        },
        "sql_answer_accuracy": {
            "value": _mean([float(score) for score in sql_scored]),
            "scored_cases": len(sql_scored),
            "reason": None if sql_scored else (
                "The provided CSV contains SQL query descriptions, not expected "
                "result values. Add an expected_sql_result JSON column to score."
            ),
        },
        "summary_by_answer_source": summary_by_source,
        "summary_by_tool": summary_by_tool,
        "per_query": records,
    }


def _price(value: str) -> float:
    try:
        price = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Token prices must be numeric.") from exc
    if price < 0:
        raise argparse.ArgumentTypeError("Token prices cannot be negative.")
    return price


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate Groq tool selection, evidence coverage, errors, latency, "
            "token usage, and optional cost."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "user_query_routing_200.csv",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Zero-based starting case index, useful with --limit for batching.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--include-answer-text", action="store_true")
    parser.add_argument("--input-price-per-million", type=_price)
    parser.add_argument("--output-price-per-million", type=_price)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "reports" / "assistant_latest.json",
    )
    args = parser.parse_args()
    if (args.input_price_per_million is None) != (
        args.output_price_per_million is None
    ):
        parser.error(
            "Provide both input and output token prices, or neither."
        )

    cases = load_cases(args.input)
    if args.offset < 0:
        parser.error("--offset cannot be negative.")
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be greater than zero.")
    if args.offset >= len(cases):
        parser.error("--offset must be less than the number of input cases.")
    cases = cases[args.offset :]
    if args.limit is not None:
        cases = cases[: args.limit]

    report = evaluate(
        cases,
        include_answer=args.include_answer_text,
        input_price_per_million=args.input_price_per_million,
        output_price_per_million=args.output_price_per_million,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_paths = write_assistant_csvs(report, args.output)
    print(json.dumps(report["summary_by_answer_source"], indent=2))
    sql_accuracy = report["sql_answer_accuracy"]
    if sql_accuracy["value"] is None:
        print("\nSQL answer accuracy: N/A; no SQL result gold is available.")
    else:
        print(
            "\nSQL answer accuracy: "
            f"{sql_accuracy['value']:.1%} "
            f"({sql_accuracy['scored_cases']} gold-labeled cases)"
        )
    print(f"Full report: {args.output}")
    print("CSV reports:")
    for path in csv_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main_cli()
