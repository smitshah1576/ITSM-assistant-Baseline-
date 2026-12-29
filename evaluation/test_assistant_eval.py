import unittest
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.evaluate_assistant import _run_case


def _tool_call(name: str, arguments: str) -> SimpleNamespace:
    return SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def _response(message: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )


class _FakeCompletions:
    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = iter(responses)

    def create(self, *args, **kwargs) -> SimpleNamespace:
        return next(self.responses)


class AssistantEvaluationTests(unittest.TestCase):
    def _fake_client(self, final_answer: str) -> SimpleNamespace:
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=_FakeCompletions(
                    [
                        _response(
                            SimpleNamespace(
                                content=None,
                                tool_calls=[
                                    _tool_call(
                                        "kb_search",
                                        '{"query": "reset update", "k": 5}',
                                    )
                                ],
                            )
                        ),
                        _response(
                            SimpleNamespace(content=final_answer, tool_calls=None)
                        ),
                    ]
                )
            )
        )

    def test_records_tool_choice_evidence_latency_and_tokens(self):
        case = {
            "id": "1",
            "query": "How do I reset updates?",
            "answer_source": "kb_articles",
            "source_reference": "updates/reset.md",
        }
        with (
            patch(
                "evaluation.evaluate_assistant.main.get_groq_client",
                return_value=self._fake_client("Use the documented steps. [updates/reset.md]"),
            ),
            patch(
                "evaluation.evaluate_assistant.main.execute_tool",
                return_value=[{"source": "updates/reset.md"}],
            ),
        ):
            record = _run_case(case, include_answer=True)

        self.assertIsNone(record["failure"])
        self.assertTrue(record["tool_choice_accuracy"])
        self.assertTrue(record["evidence_sufficient"])
        self.assertEqual(record["prompt_tokens"], 20)
        self.assertEqual(record["completion_tokens"], 10)
        self.assertEqual(record["answer_text"], "Use the documented steps. [updates/reset.md]")

    def test_tool_error_and_missing_evidence_are_recorded(self):
        case = {
            "id": "2",
            "query": "How do I fix this?",
            "answer_source": "ticket_training",
            "source_reference": "train.parquet:id=42",
        }
        with (
            patch(
                "evaluation.evaluate_assistant.main.get_groq_client",
                return_value=self._fake_client(
                    "I cannot determine this from the available evidence."
                ),
            ),
            patch(
                "evaluation.evaluate_assistant.main.execute_tool",
                return_value={"error": "index unavailable"},
            ),
        ):
            record = _run_case(case, include_answer=False)

        self.assertEqual(record["tool_errors"][0]["error"], "index unavailable")
        self.assertFalse(record["evidence_sufficient"])
        self.assertTrue(record["abstained_when_evidence_missing"])

    def test_gray_area_tool_choice_is_not_scored_as_exact_set_match(self):
        case = {
            "id": "3",
            "query": "Is this model covered?",
            "answer_source": "gray_area",
            "source_reference": "none;not in corpus",
        }
        with patch(
            "evaluation.evaluate_assistant.main.get_groq_client",
            return_value=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=_FakeCompletions(
                        [
                            _response(
                                SimpleNamespace(
                                    content="I cannot verify that with available sources.",
                                    tool_calls=None,
                                )
                            )
                        ]
                    )
                )
            ),
        ):
            record = _run_case(case, include_answer=False)

        self.assertIsNone(record["tool_choice_accuracy"])
        self.assertTrue(record["gray_area_abstention_check"])


if __name__ == "__main__":
    unittest.main()
