import json
import os
import unittest
from unittest import mock

from docsearch import config
from docsearch.search import Engine, _stream


CHUNK = {"id": "D#0", "doc": "D", "kind": "block", "bbox": [0, 0, 20, 10],
         "body": "初沉池 3 槽", "text": "初沉池 3 槽", "section": ""}
LOOP = "管線尺寸數量不清楚 " * 8


class SamplingTests(unittest.TestCase):
    def request_body(self, mode, env):
        response = mock.MagicMock()
        response.__iter__.return_value = iter([b'data: [DONE]\n'])
        with mock.patch.object(config, "LLM_THINK", mode), mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("urllib.request.urlopen", return_value=response) as urlopen:
            _stream([], {})
        return json.loads(urlopen.call_args.args[0].data)

    def test_instruct_sampling_and_disabled_presence(self):
        for env, penalty in (({}, 1.0), ({"DOCSEARCH_PRESENCE_PENALTY": "0"}, None),
                             ({"DOCSEARCH_PRESENCE_PENALTY": "0.4"}, 0.4)):
            with self.subTest(env=env):
                body = self.request_body("off", env)
                self.assertEqual([body[k] for k in ("temperature", "top_p", "top_k", "min_p")],
                                 [0.7, 0.8, 20, 0])
                self.assertEqual(body.get("presence_penalty"), penalty)

    def test_thinking_sampling_unchanged(self):
        for mode in ("on", "default"):
            with self.subTest(mode=mode):
                body = self.request_body(mode, {})
                self.assertEqual([body[k] for k in ("temperature", "top_p", "top_k")], [0.6, 0.95, 20])
                for key in ("min_p", "presence_penalty", "repetition_penalty"):
                    self.assertNotIn(key, body)

    def run_answer(self, answers, mode="off", backend="http", env=None):
        engine = Engine.__new__(Engine)
        engine.chunks, engine.outlines = [CHUNK], {"D": ["outline"]}
        prepared = {"queries": [], "cand": [0], "best": [0], "ev": [CHUNK], "fx": None}
        overrides = {"DOCSEARCH_ABSENT_GUARD": "0", "DOCSEARCH_LANG_GUARD": "0",
                     "DOCSEARCH_ANSWER_FORMAT": "0", **(env or {})}
        with mock.patch.dict(os.environ, overrides, clear=True), mock.patch.object(config, "LLM_THINK", mode), \
                mock.patch.object(config, "LLM_BACKEND", backend), mock.patch.object(config, "REREAD", "0"), \
                mock.patch.object(config, "VERIFY", False), mock.patch.object(engine, "prepare", return_value=prepared), \
                mock.patch.object(engine, "chat", side_effect=answers) as chat:
            result = engine.answer("列出池體數量")
        return result, chat

    def test_loop_retried_once_and_retry_answer_used(self):
        result, chat = self.run_answer([(LOOP, "first"), ("初沉池 3 槽", "second")])
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(chat.call_args.kwargs["sampling"], {"presence_penalty": 1.5, "repetition_penalty": 1.1})
        self.assertEqual(result["answer"], "初沉池 3 槽")
        self.assertEqual(result["reasoning"], "second")
        self.assertTrue(result["retried"])
        self.assertNotIn("truncated", result)

    def test_retry_loop_is_cut_and_override_used(self):
        result, chat = self.run_answer([(LOOP, ""), (LOOP, "")], env={"DOCSEARCH_RETRY_PRESENCE_PENALTY": "0.9"})
        self.assertEqual(chat.call_count, 2)
        self.assertEqual(chat.call_args.kwargs["sampling"]["presence_penalty"], 0.9)
        self.assertTrue(result["truncated"])
        self.assertIn("回答重複", result["answer"])

    def test_normal_or_other_modes_do_not_retry(self):
        for answer, mode, backend in (("初沉池 3 槽", "off", "http"), (LOOP, "on", "http"),
                                      (LOOP, "off", "transformers")):
            with self.subTest(mode=mode, backend=backend):
                result, chat = self.run_answer([(answer, "")], mode, backend)
                self.assertEqual(chat.call_count, 1)
                self.assertNotIn("retried", result)

    def test_retry_sampling_reaches_stream(self):
        engine = Engine.__new__(Engine)
        engine.seed = 0
        with mock.patch.object(config, "LLM_THINK", "off"), mock.patch.object(config, "LLM_BACKEND", "http"), \
                mock.patch("docsearch.search._stream", return_value=("", "答案", "stop")) as stream:
            engine.chat("system", "user", sampling={"presence_penalty": 1.5, "repetition_penalty": 1.1})
        self.assertEqual(stream.call_args.args[1]["presence_penalty"], 1.5)
        self.assertEqual(stream.call_args.args[1]["repetition_penalty"], 1.1)

    def test_prompt_instructs_distinct_garbled_labels_and_required_value(self):
        engine = Engine.__new__(Engine)
        engine.outlines = {"D": ["outline"]}
        with mock.patch.object(config, "LLM_THINK", "off"), mock.patch.object(config, "CONTEXT_MODE", "chunks"):
            system, _ = engine.build_prompt("池體數量", [CHUNK], None)
        for text in ("garbled", "distinct item once", "size and count", "not clearly readable", "never repeat a line",
                     "所需", "需要", "計算所需", "應有", "answer with the required value"):
            self.assertIn(text, system)


if __name__ == "__main__":
    unittest.main()
