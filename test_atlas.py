"""Regression suite; runs without Ollama or external services."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import requests

import codecheck
import denkmodell
import team_local


def reply(value, done_reason="stop"):
    response = Mock()
    response.json.return_value = {"message": {"content": value}, "done_reason": done_reason}
    return response


class CodeChecks(unittest.TestCase):
    def test_reference_cases(self):
        cases = json.loads(Path(__file__).with_name("code_cases.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(len(cases), 100)
        for language, expression, expected in cases:
            with self.subTest(language=language, expression=expression):
                self.assertEqual(codecheck.solve(f"{language}. Was ergibt {expression}?"), expected)

    def test_unsupported_and_unsafe_expressions(self):
        expressions = [
            'open("private.txt")', '__import__("os")', 'eval("1+2")', 'exec("pass")',
            'foo.bar', '[x for x in range(10)]', '2**1000', 'sum(range(10001))',
            '1/0', '1//0', '[1,2][8]', 'range(0,3,0)', 'True', '2**31',
            'range(5, 1, 0)', 'sum([True])',
        ]
        for expression in expressions:
            with self.subTest(expression=expression):
                self.assertIsNone(codecheck.solve(f"Python. Was ergibt {expression}?"))


class RoutingChecks(unittest.TestCase):
    question = "Bitte programmiere einen neuen Algorithmus und prüfe seine Berechnung."
    history = [{"role": "user", "content": question}]

    def test_primary_success(self):
        with patch.object(team_local.requests, "post", return_value=reply('"Coder+DeepSeek"')) as post:
            self.assertEqual(team_local.select(self.question, self.history), ["Coder", "DeepSeek"])
            self.assertEqual(post.call_count, 1)
            self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen3.6:27b")

    def test_primary_unavailable_falls_back(self):
        for failure in (requests.Timeout(), requests.ConnectionError(), reply('"Unknown"'), reply("bad JSON")):
            with self.subTest(failure=type(failure).__name__):
                with patch.object(team_local.requests, "post", side_effect=[failure, reply('"Coder"')]) as post:
                    with self.assertLogs("atlas.models", level="INFO") as logs:
                        self.assertEqual(team_local.select(self.question, self.history), ["Coder"])
                    self.assertEqual([call.kwargs["json"]["model"] for call in post.call_args_list], ["qwen3.6:27b", "qwen3:14b"])
                    self.assertIn("fallback", " ".join(logs.output))
                    self.assertNotIn(self.question, " ".join(logs.output))

    def test_http_failure_uses_fallback(self):
        failure=reply('"Coder"')
        failure.raise_for_status.side_effect=requests.HTTPError("sensitive response content")
        with patch.object(team_local.requests, "post", side_effect=[failure, reply('"DeepSeek"')]):
            with self.assertLogs("atlas.models", level="WARNING") as logs:
                self.assertEqual(team_local.select(self.question, self.history), ["DeepSeek"])
            self.assertNotIn("sensitive response content", " ".join(logs.output))

    def test_primary_declines_without_fallback(self):
        with patch.object(team_local.requests, "post", return_value=reply('"Atlas"')) as post:
            self.assertEqual(team_local.select(self.question, self.history), [])
            post.assert_called_once()

    def test_private_explicit_exclusions(self):
        for question in ("Privat: Bitte programmiere etwas", "Nur Atlas, bitte programmiere etwas", "Code: Bitte programmiere etwas"):
            with patch.object(team_local.requests, "post") as post:
                self.assertEqual(team_local.select(question, []), [])
                post.assert_not_called()

    def test_both_fail_and_continue(self):
        with patch.object(team_local.requests, "post", side_effect=requests.Timeout()):
            with self.assertLogs("atlas.models", level="ERROR"):
                self.assertEqual(team_local.select(self.question, self.history), [])

    def test_specialist_failure(self):
        with patch.object(team_local.requests, "post", side_effect=requests.ConnectionError("private content")):
            with self.assertLogs("atlas.models", level="WARNING") as logs:
                self.assertEqual(team_local.advise("Coder", self.question, "private context"), "")
            self.assertNotIn("private", " ".join(logs.output))

    def test_successful_consultation_and_feedback(self):
        reports=[]
        with patch.object(team_local,"select",return_value=["Coder","DeepSeek"]):
            with patch.object(team_local,"advise",side_effect=lambda name,*args: name+" result"):
                result=team_local.consult(self.question,self.history,report=reports.append)
        self.assertIn("Coder result",result)
        self.assertIn("DeepSeek result",result)
        self.assertEqual(reports,["Atlas + Coder + DeepSeek","Atlas + Coder + DeepSeek"])

    def test_main_fallback_logged(self):
        with patch.object(denkmodell.requests,"post",side_effect=[requests.Timeout(),reply("Eine Antwort")]):
            with self.assertLogs("atlas.models",level="INFO") as logs:
                result=denkmodell.generate("Test",self.history,False,"")
            self.assertIn("Eine Antwort",result)
            self.assertIn("fallback"," ".join(logs.output))


if __name__ == "__main__":
    unittest.main()
