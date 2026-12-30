import csv
import tempfile
import unittest
import math
import json
from types import SimpleNamespace
from pathlib import Path

from evaluation.common import (
    EXPECTED_TOOLS,
    canonical_source_ids,
    kb_references,
    load_cases,
    parse_sql_gold,
    retrieval_metrics,
    sql_result_matches,
    ticket_references,
)
from evaluation.reporting import write_report_csvs
from evaluation.combine_assistant_reports import combine_reports


class EvaluationInputTests(unittest.TestCase):
    def test_loads_both_supported_reference_column_names(self):
        for column in ("source_reference", "answer_references"):
            with self.subTest(column=column), tempfile.TemporaryDirectory() as temp_dir:
                csv_path = Path(temp_dir) / "cases.csv"
                csv_path.write_text(
                    f"id,query,answer_source,{column}\n"
                    "01,Help,kb_and_ticket_training,"
                    "networking/example.md;train.parquet:id=42\n",
                    encoding="utf-8",
                )
                case = load_cases(csv_path)[0]

                self.assertEqual(case["source_reference"], (
                    "networking/example.md;train.parquet:id=42"
                ))
                self.assertEqual(kb_references(case), {"networking/example.md"})
                self.assertEqual(ticket_references(case), {"42"})

    def test_expected_tools_distinguish_combined_and_gray_area_cases(self):
        self.assertEqual(
            EXPECTED_TOOLS["kb_and_ticket_training"],
            {"kb_search", "ticket_search"},
        )
        self.assertEqual(EXPECTED_TOOLS["gray_area"], set())

    def test_canonical_source_ids_deduplicates_results(self):
        ids = canonical_source_ids(
            "kb_search",
            [
                SimpleNamespace(
                    metadata={"source_path": "Networking/example.md"}
                ),
                {"source": "networking/example.md"},
            ],
        )
        self.assertEqual(ids, ["networking/example.md"])


class RetrievalMetricTests(unittest.TestCase):
    def test_metrics_use_relevant_source_ranks_and_returned_context_count(self):
        metrics = retrieval_metrics(
            ["a", "irrelevant", "b"],
            {"a", "b"},
            k=2,
        )

        self.assertEqual(metrics["recall"], 0.5)
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertAlmostEqual(
            metrics["ndcg"],
            1 / (1 + 1 / math.log2(3)),
        )
        self.assertEqual(metrics["context_precision"], 0.5)

    def test_empty_retrieval_has_zero_metrics(self):
        metrics = retrieval_metrics([], {"expected"}, k=5)

        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["mrr"], 0.0)
        self.assertEqual(metrics["ndcg"], 0.0)
        self.assertEqual(metrics["context_precision"], 0.0)


class SqlGoldTests(unittest.TestCase):
    def test_exact_sql_result_match_with_optional_column_check(self):
        expected = parse_sql_gold(
            '{"columns": ["priority"], "rows": [["high"], ["low"]]}'
        )
        self.assertTrue(
            sql_result_matches(
                expected,
                {
                    "columns": ["priority"],
                    "rows": [("high",), ("low",)],
                },
            )
        )
        self.assertFalse(
            sql_result_matches(
                expected,
                {"columns": ["priority"], "rows": [["high"]]},
            )
        )

    def test_missing_sql_gold_is_not_scored(self):
        self.assertIsNone(parse_sql_gold(None))
        self.assertIsNone(sql_result_matches(None, {"rows": []}))


class CsvReportTests(unittest.TestCase):
    def test_retrieval_report_exports_flat_metric_rows(self):
        report = {
            "ks": [1, 3],
            "summary": {
                "kb_search": {
                    "evaluated_queries": 1,
                    "failures": 0,
                    "mean_latency_seconds": 0.1,
                    "median_latency_seconds": 0.1,
                    "metrics_at_k": {
                        "1": {"recall": 1.0, "mrr": 1.0},
                    },
                }
            },
            "per_query": [
                {
                    "id": "01",
                    "answer_source": "kb_articles",
                    "retrievers": {
                        "kb_search": {
                            "latency_seconds": 0.1,
                            "relevant_source_count": 1,
                            "retrieved_source_ids": ["example.md"],
                            "metrics_at_k": {"1": {"recall": 1.0, "mrr": 1.0}},
                        }
                    },
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            json_path = Path(temp_dir) / "retrieval_latest.json"
            csv_paths = write_report_csvs(report, json_path)
            with csv_paths[0].open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))

        self.assertEqual(len(csv_paths), 2)
        self.assertEqual(row["id"], "01")
        self.assertEqual(row["recall@1"], "1.0")
        self.assertEqual(
            json.loads(row["retrieved_source_ids"]),
            ["example.md"],
        )

    def test_assistant_report_exports_query_tool_and_model_call_tables(self):
        report = {
            "per_query": [
                {
                    "id": "02",
                    "answer_source": "ticket_training",
                    "expected_tools": ["ticket_search"],
                    "actual_tools": ["ticket_search"],
                    "tool_choice_accuracy": True,
                    "tool_calls": [
                        {
                            "name": "ticket_search",
                            "latency_seconds": 0.2,
                            "result_count": 3,
                        }
                    ],
                    "model_calls": [
                        {
                            "phase": "assistant",
                            "latency_seconds": 0.5,
                            "prompt_tokens": 10,
                            "completion_tokens": 4,
                        }
                    ],
                }
            ],
            "summary_by_answer_source": {
                "ticket_training": {"case_count": 1}
            },
            "summary_by_tool": {"ticket_search": {"call_count": 1}},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            json_path = Path(temp_dir) / "assistant_latest.json"
            csv_paths = write_report_csvs(report, json_path)
            with csv_paths[1].open(encoding="utf-8-sig", newline="") as stream:
                tool_row = next(csv.DictReader(stream))
            with csv_paths[2].open(encoding="utf-8-sig", newline="") as stream:
                model_row = next(csv.DictReader(stream))

        self.assertEqual(len(csv_paths), 5)
        self.assertEqual(tool_row["tool"], "ticket_search")
        self.assertEqual(tool_row["result_count"], "3")
        self.assertEqual(model_row["prompt_tokens"], "10")


class AssistantReportCombinationTests(unittest.TestCase):
    def _record(
        self,
        case_id: str,
        *,
        failure: str | None = None,
    ) -> dict:
        return {
            "id": case_id,
            "answer_source": "kb_articles",
            "expected_tools": ["kb_search"],
            "actual_tools": ["kb_search"],
            "tool_choice_accuracy": failure is None,
            "evidence_sufficient": failure is None,
            "likely_abstained_by_heuristic": False,
            "tool_errors": [],
            "tool_calls": [],
            "model_calls": [],
            "model_call_count": 1,
            "total_latency_seconds": 0.1,
            "model_latency_seconds": 0.1,
            "token_usage_complete": False,
            "failure": failure,
        }

    def _batch(self, *records: dict) -> dict:
        return {
            "model": "test-model",
            "case_count": len(records),
            "pricing_per_million_tokens": {"input": None, "output": None},
            "per_query": list(records),
        }

    def test_combines_batches_and_excludes_api_failures_from_quality_metrics(self):
        first = self._batch(self._record("01"))
        second = self._batch(
            self._record("02", failure="RateLimitError: quota exceeded")
        )

        combined = combine_reports(
            [first, second],
            [
                {"id": "01", "answer_source": "kb_articles"},
                {"id": "02", "answer_source": "kb_articles"},
            ],
        )

        summary = combined["summary_by_answer_source"]["kb_articles"]
        self.assertEqual(combined["case_count"], 2)
        self.assertEqual([row["id"] for row in combined["per_query"]], ["01", "02"])
        self.assertEqual(summary["failure_count"], 1)
        self.assertEqual(summary["tool_choice_accuracy"], 1.0)
        self.assertEqual(summary["evidence_sufficiency_rate"], 1.0)
        self.assertIsNone(combined["per_query"][1]["tool_choice_accuracy"])

    def test_rejects_duplicate_and_missing_case_ids(self):
        duplicate = self._batch(self._record("01"))
        with self.assertRaisesRegex(ValueError, "multiple reports"):
            combine_reports(
                [duplicate, duplicate],
                [
                    {"id": "01", "answer_source": "kb_articles"},
                    {"id": "02", "answer_source": "kb_articles"},
                ],
            )

        with self.assertRaisesRegex(ValueError, "missing IDs"):
            combine_reports(
                [duplicate],
                [
                    {"id": "01", "answer_source": "kb_articles"},
                    {"id": "02", "answer_source": "kb_articles"},
                ],
            )


if __name__ == "__main__":
    unittest.main()
