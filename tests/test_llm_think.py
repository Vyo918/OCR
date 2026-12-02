import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from docsearch import config
from docsearch.search import Engine, _stream


class LlmThinkTests(unittest.TestCase):
    def test_environment_values(self):
        for value, expected in ((None, "default"), ("", "default"), ("default", "default"),
                                ("on", "on"), ("off", "off"), ("invalid", None)):
            with self.subTest(value=value):
                env = os.environ.copy()
                env.pop("DOCSEARCH_LLM_THINK", None)
                if value is not None:
                    env["DOCSEARCH_LLM_THINK"] = value
                result = subprocess.run([sys.executable, "-c", "from docsearch.config import LLM_THINK; print(LLM_THINK)"],
                                        env=env, capture_output=True, text=True)
                if expected is None:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("DOCSEARCH_LLM_THINK must be default, on or off", result.stderr)
                else:
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)

    def test_first_request_and_empty_reasoning_answer(self):
        engine = Engine.__new__(Engine)
        engine.seed = 7
        for mode, budget, extra in (("default", 15, {}), ("on", 15, {"chat_template_kwargs": {"enable_thinking": True}}),
                                    ("off", 5, {"chat_template_kwargs": {"enable_thinking": False}})):
            for content, finish in (("answer", "stop"), ("<think></think>answer", "stop"),
                                    ("answer", "length")):
                if finish == "length" and mode != "off":
                    continue
                with self.subTest(mode=mode, content=content, finish=finish), \
                        mock.patch.object(config, "LLM_THINK", mode), mock.patch.object(config, "SEED_SET", True), \
                        mock.patch("docsearch.search._complete", side_effect=AssertionError("unexpected fallback")), \
                        mock.patch("docsearch.search._stream", return_value=("", content, finish)) as stream:
                    self.assertEqual(engine._chat_http("system", "user", 10, 5), ("answer", ""))
                    stream.assert_called_once_with(
                        [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
                        {"seed": 7, "max_tokens": budget, **extra})


    def test_think_off_temperature_in_request(self):
        for value, expected in ((None, 0.7), ("0.25", 0.25), ("0", 0.0)):
            with self.subTest(value=value):
                env = {} if value is None else {"DOCSEARCH_TEMPERATURE": value}
                response = mock.MagicMock()
                response.__iter__.return_value = iter([b"data: [DONE]\n"])
                with mock.patch.dict(os.environ, env, clear=True), \
                        mock.patch.object(config, "LLM_THINK", "off"), \
                        mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
                    _stream([], {})
                self.assertEqual(json.loads(urlopen.call_args.args[0].data)["temperature"], expected)

    def test_thinking_ignores_temperature_setting(self):
        response = mock.MagicMock()
        response.__iter__.return_value = iter([b"data: [DONE]\n"])
        with mock.patch.dict(os.environ, {"DOCSEARCH_TEMPERATURE": "0"}, clear=True), \
                mock.patch.object(config, "LLM_THINK", "on"), \
                mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
            _stream([], {})
        self.assertEqual(json.loads(urlopen.call_args.args[0].data)["temperature"], 0.6)

    def test_retry_request_preserves_configured_temperature(self):
        engine = Engine.__new__(Engine)
        engine.seed = 0
        engine.chunks, engine.outlines = [], {}
        prepared = {"queries": [], "cand": [], "best": [], "ev": [], "fx": None}
        responses = []
        for text in ("repeated text " * 8, "final answer"):
            response = mock.MagicMock()
            payload = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
            response.__iter__.return_value = iter([f"data: {json.dumps(payload)}\n".encode(), b"data: [DONE]\n"])
            responses.append(response)
        env = {"DOCSEARCH_TEMPERATURE": "0", "DOCSEARCH_RETRY_PRESENCE_PENALTY": "0.9",
               "DOCSEARCH_ABSENT_GUARD": "0", "DOCSEARCH_LANG_GUARD": "0", "DOCSEARCH_ANSWER_FORMAT": "0"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(config, "LLM_THINK", "off"), mock.patch.object(config, "LLM_BACKEND", "http"), \
                mock.patch.object(config, "REREAD", "0"), mock.patch.object(config, "VERIFY", False), \
                mock.patch.object(engine, "prepare", return_value=prepared), \
                mock.patch.object(engine, "build_prompt", return_value=("system", "user")), \
                mock.patch("urllib.request.urlopen", side_effect=responses) as urlopen:
            result = engine.answer("question")
        self.assertEqual(result["answer"], "final answer")
        self.assertTrue(result["retried"])
        self.assertEqual(len(urlopen.call_args_list), 2)
        body = json.loads(urlopen.call_args_list[1].args[0].data)
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["presence_penalty"], 0.9)
        self.assertEqual(body["repetition_penalty"], 1.1)


if __name__ == "__main__":
    unittest.main()
