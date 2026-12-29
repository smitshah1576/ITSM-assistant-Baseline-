import csv
import json
import math
import re
from pathlib import Path
from typing import Any


EXPECTED_TOOLS = {
    "kb_articles": {"kb_search"},
    "ticket_training": {"ticket_search"},
    "kb_and_ticket_training": {"kb_search", "ticket_search"},
    "text_to_sql": {"text_to_sql"},
    "gray_area": set(),
}

TICKET_REFERENCE = re.compile(r"(?:train\.parquet:)?id=(.+)", re.IGNORECASE)


def load_cases(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not {"id", "query", "answer_source"}.issubset(
            reader.fieldnames
        ):
            raise ValueError(
                "The evaluation CSV must contain id, query, and answer_source columns."
            )
        reference_columns = [
            name
            for name in ("answer_references", "source_reference")
            if name in reader.fieldnames
        ]
        if not reference_columns:
            raise ValueError(
                "The evaluation CSV must contain answer_references or source_reference."
            )

        cases = []
        for row in reader:
            row["source_reference"] = next(
                (row.get(name, "") for name in reference_columns if row.get(name, "")),
                "",
            )
            row["answer_source"] = (row.get("answer_source") or "").strip()
            if row["answer_source"] not in EXPECTED_TOOLS:
                raise ValueError(
                    f"Unknown answer_source {row['answer_source']!r} "
                    f"for case {row.get('id', '<unknown>')}."
                )
            if not (row.get("query") or "").strip():
                raise ValueError(
                    f"Case {row.get('id', '<unknown>')} has an empty query."
                )
            if row["answer_source"] == "text_to_sql":
                parse_sql_gold(row.get("expected_sql_result"))
            cases.append(row)
    if not cases:
        raise ValueError(f"No evaluation cases found in {path}.")
    return cases


def split_references(case: dict[str, str]) -> list[str]:
    return [
        reference.strip()
        for reference in case.get("source_reference", "").split(";")
        if reference.strip()
    ]


def kb_references(case: dict[str, str]) -> set[str]:
    return {
        reference.replace("\\", "/").casefold()
        for reference in split_references(case)
        if reference.casefold().endswith(".md")
    }


def ticket_references(case: dict[str, str]) -> set[str]:
    ticket_ids = set()
    for reference in split_references(case):
        match = TICKET_REFERENCE.search(reference)
        if match:
            ticket_ids.add(match.group(1).strip())
    return ticket_ids


def canonical_source_ids(tool_name: str, results: Any) -> list[str]:
    if not isinstance(results, list):
        return []

    source_ids = []
    for result in results:
        if tool_name == "kb_search":
            if isinstance(result, dict):
                source = result.get("source")
            else:
                metadata = getattr(result, "metadata", {})
                source = metadata.get("source_path") if isinstance(metadata, dict) else None
            if source:
                source_ids.append(str(source).replace("\\", "/").casefold())
        elif tool_name == "ticket_search" and isinstance(result, dict):
            ticket_id = result.get("id")
            if ticket_id is not None:
                source_ids.append(str(ticket_id).strip())
    return list(dict.fromkeys(source_ids))


def retrieval_metrics(
    retrieved_ids: list[str], relevant_ids: set[str], k: int
) -> dict[str, float]:
    if not relevant_ids:
        raise ValueError("At least one relevant source is required.")
    if k <= 0:
        raise ValueError("k must be greater than zero.")

    top_ids = retrieved_ids[:k]
    relevant_ranks = [
        rank
        for rank, source_id in enumerate(top_ids, start=1)
        if source_id in relevant_ids
    ]
    hit_count = len(relevant_ranks)
    dcg = sum(1 / math.log2(rank + 1) for rank in relevant_ranks)
    ideal_hits = min(len(relevant_ids), k)
    ideal_dcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )
    return {
        "recall": hit_count / len(relevant_ids),
        "mrr": 1 / relevant_ranks[0] if relevant_ranks else 0.0,
        "ndcg": dcg / ideal_dcg if ideal_dcg else 0.0,
        "context_precision": hit_count / len(top_ids) if top_ids else 0.0,
    }


def expected_retrieval_references(
    case: dict[str, str], tool_name: str
) -> set[str]:
    if tool_name == "kb_search":
        return kb_references(case)
    if tool_name == "ticket_search":
        return ticket_references(case)
    raise ValueError(f"{tool_name!r} is not a retrieval tool.")


def parse_sql_gold(raw_value: str | None) -> dict[str, Any] | None:
    if not raw_value or not raw_value.strip():
        return None
    try:
        expected = json.loads(raw_value)
    except json.JSONDecodeError as exc:
        raise ValueError("expected_sql_result must be valid JSON.") from exc
    if not isinstance(expected, dict) or not isinstance(expected.get("rows"), list):
        raise ValueError(
            "expected_sql_result must be a JSON object with a rows array."
        )
    if "columns" in expected and not isinstance(expected["columns"], list):
        raise ValueError("expected_sql_result.columns must be a JSON array.")
    if any(not isinstance(row, list) for row in expected["rows"]):
        raise ValueError("Every expected_sql_result row must be a JSON array.")
    return expected


def sql_result_matches(
    expected: dict[str, Any] | None, result: Any
) -> bool | None:
    if expected is None:
        return None
    if not isinstance(result, dict) or result.get("error"):
        return False
    actual_rows = result.get("rows")
    if not isinstance(actual_rows, list):
        return False
    if "columns" in expected and result.get("columns") != expected["columns"]:
        return False
    normalized_rows = [
        list(row) if isinstance(row, (list, tuple)) else row
        for row in actual_rows
    ]
    return normalized_rows == expected["rows"]
