import tempfile
import unittest
import math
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


if __name__ == "__main__":
    unittest.main()
