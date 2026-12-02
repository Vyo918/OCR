import os
import unittest
from unittest import mock

from docsearch import config
from docsearch.search import Engine, cut_repetition


NOTE = "\n（回答重複，已截斷）"
PREFIX = "管件清單如下：\n"
LOOP = "4°PVC,通氧管×1支(图上方) 6°PVC,通氧管×2支 "
CHUNK = {"id": "D#0", "doc": "D", "kind": "block", "bbox": [0, 0, 20, 10], "body": "初沉池 3 槽", "text": "初沉池 3 槽", "section": ""}


class CutRepetitionTests(unittest.TestCase):
    def test_loop_is_cut_after_first_occurrence(self):
        cut, flagged = cut_repetition(PREFIX + LOOP * 50)
        self.assertTrue(flagged)
        self.assertEqual(cut, PREFIX + LOOP + NOTE)

    def test_whitespace_differences_between_repeats_are_ignored(self):
        text = "前言\n" + "alpha beta" + "alpha  beta" + "alpha\nbeta" + "alpha beta" + "alp"
        cut, flagged = cut_repetition(text)
        self.assertTrue(flagged)
        self.assertEqual(cut, "前言\nalpha beta" + NOTE)

    def test_normal_answers_are_unchanged(self):
        for ans in ("(1) 89.11 m³\n(2) 89.11 m³\n(3) 44.88 m³",
                    "chunk ids used: raft#482, raft#15, sys#388, sys#368",
                    "425 CMD\n\nsys#388, sys#368",
                    "There are 3 tanks in use, 89.11 m3 each [00#585]."):
            with self.subTest(ans=ans):
                self.assertEqual(cut_repetition(ans), (ans, False))

    def test_repeat_followed_by_a_conclusion_is_kept(self):
        rows = "- 需要揚程 = 8.89m × 1.2 = 10.7m\n" * 4
        ans = "依據：\n" + rows + "\n結論：揚程要求是 >17 M。"
        self.assertEqual(cut_repetition(ans), (ans, False))

    def test_loop_drifting_between_scripts_is_cut(self):
        drifted = LOOP.replace("图", "圖")
        cut, flagged = cut_repetition(PREFIX + LOOP * 12 + drifted * 2 + drifted[:20])
        self.assertTrue(flagged)
        self.assertEqual(cut, PREFIX + LOOP + NOTE)


class AnswerLoopTests(unittest.TestCase):
    def run_answer(self, answer):
        e = Engine.__new__(Engine)
        e.chunks = [CHUNK]
        e.outlines = {"D": ["outline"]}
        prepared = {"queries": [], "cand": [0], "best": [0], "ev": [CHUNK], "fx": None}
        overrides = {"DOCSEARCH_ABSENT_GUARD": "0", "DOCSEARCH_LANG_GUARD": "0"}
        with mock.patch.dict(os.environ, overrides), mock.patch.object(config, "REREAD", "0"), \
                mock.patch.object(config, "VERIFY", False), mock.patch.object(e, "prepare", return_value=prepared), \
                mock.patch.object(e, "chat", return_value=(answer, "")) as chat:
            return e.answer("How many primary sedimentation tanks are there?"), chat

    def test_looping_answer_is_cut_and_flagged(self):
        raw = PREFIX + LOOP * 50
        result, chat = self.run_answer(raw)
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(result["answer"], PREFIX + LOOP + NOTE)
        self.assertEqual(result["answer_raw"], raw)
        self.assertIs(result["truncated"], True)

    def test_normal_answer_is_not_flagged(self):
        result, chat = self.run_answer("There are 3 tanks in use, 89.11 m3 each [00#585].")
        self.assertEqual(chat.call_count, 1)
        self.assertNotIn("truncated", result)


class ChatHttpMaxTokensTests(unittest.TestCase):
    def max_tokens(self, think):
        e = Engine.__new__(Engine)
        e.seed = 0
        with mock.patch.object(config, "LLM_THINK", think), \
                mock.patch("docsearch.search._stream", return_value=("", "答案", "stop")) as stream:
            e._chat_http("system", "user", 7000, 1500)
        return stream.call_args.args[1]["max_tokens"]

    def test_think_off_sends_answer_budget_only(self):
        self.assertEqual(self.max_tokens("off"), 1500)

    def test_think_on_sends_thinking_plus_answer_budget(self):
        self.assertEqual(self.max_tokens("on"), 8500)

    def test_think_default_sends_thinking_plus_answer_budget(self):
        self.assertEqual(self.max_tokens("default"), 8500)


if __name__ == "__main__":
    unittest.main()
