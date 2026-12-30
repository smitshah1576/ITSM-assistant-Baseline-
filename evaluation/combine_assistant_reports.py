import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import DATA_DIR
from evaluation.common import load_cases
from evaluation.evaluate_assistant import _summarize
from evaluation.reporting import write_assistant_csvs


def combine_reports(
    reports: list[dict[str, Any]],
    expected_cases: list[dict[str, str]],
) -> dict[str, Any]:
    if not reports:
        raise ValueError("Provide at least one assistant report.")

    models = {report.get("model") for report in reports}
    if len(models) != 1:
        raise ValueError("All batch reports must use the same model.")

    pricing_values = {
        (
            report.get("pricing_per_million_tokens", {}).get("input"),
            report.get("pricing_per_million_tokens", {}).get("output"),
        )
        for report in reports
    }
    if len(pricing_values) != 1:
        raise ValueError("All batch reports must use the same token pricing.")
    input_price, output_price = pricing_values.pop()

    expected_ids = [str(case["id"]) for case in expected_cases]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("The evaluation input contains duplicate case IDs.")
    expected_id_set = set(expected_ids)
    expected_sources = {
        str(case["id"]): case["answer_source"] for case in expected_cases
    }

    records_by_id: dict[str, dict[str, Any]] = {}
    for report in reports:
        report_records = report.get("per_query")
        if not isinstance(report_records, list):
            raise ValueError("Each report must contain a per_query array.")
        if report.get("case_count") != len(report_records):
            raise ValueError("A report's case_count does not match its per_query rows.")

        for source_record in report_records:
            case_id = str(source_record.get("id", ""))
            if not case_id:
                raise ValueError("A report contains a case without an ID.")
            if case_id in records_by_id:
                raise ValueError(f"Case ID {case_id!r} appears in multiple reports.")
            if case_id not in expected_id_set:
                raise ValueError(f"Unexpected case ID {case_id!r} in a report.")

            record = dict(source_record)
            if record.get("answer_source") != expected_sources[case_id]:
                raise ValueError(
                    f"Answer source for case {case_id!r} does not match the input."
                )
            if record.get("failure"):
                record["tool_choice_accuracy"] = None
                record["evidence_sufficient"] = None
                record["likely_abstained_by_heuristic"] = None
                if record.get("answer_source") == "gray_area":
                    record["gray_area_abstention_check"] = None
            records_by_id[case_id] = record

    missing_ids = expected_id_set - records_by_id.keys()
    if missing_ids:
        preview = ", ".join(sorted(missing_ids)[:10])
        raise ValueError(
            f"Reports cover {len(records_by_id)} of {len(expected_ids)} input "
            f"cases; missing IDs include: {preview}"
        )

    records = [records_by_id[case_id] for case_id in expected_ids]
    scored_sql = [
        row["sql_answer_accuracy"]
        for row in records
        if row.get("answer_source") == "text_to_sql"
        and row.get("sql_answer_accuracy") is not None
    ]
    summary_by_source, summary_by_tool = _summarize(
        records,
        input_price is not None and output_price is not None,
    )

    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": models.pop(),
        "case_count": len(records),
        "pricing_per_million_tokens": {
            "input": input_price,
            "output": output_price,
        },
        "sql_answer_accuracy": {
            "value": (
                sum(float(value) for value in scored_sql) / len(scored_sql)
                if scored_sql
                else None
            ),
            "scored_cases": len(scored_sql),
            "reason": (
                None
                if scored_sql
                else (
                    "The provided CSV contains SQL query descriptions, not expected "
                    "result values. Add an expected_sql_result JSON column to score."
                )
            ),
        },
        "summary_by_answer_source": summary_by_source,
        "summary_by_tool": summary_by_tool,
        "per_query": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine complete, non-overlapping assistant batch reports."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "user_query_routing_200.csv",
        help="Original complete evaluation CSV used to validate case coverage.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "reports" / "assistant_combined.json",
    )
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()

    cases = load_cases(args.input)
    batch_reports = []
    for path in args.reports:
        batch_reports.append(json.loads(path.read_text(encoding="utf-8")))
    report = combine_reports(batch_reports, cases)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_paths = write_assistant_csvs(report, args.output)
    print(f"Combined {report['case_count']} cases into {args.output}")
    print("CSV reports:")
    for path in csv_paths:
        print(f"  {path}")


if __name__ == "__main__":
    main()
