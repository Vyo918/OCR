import contextlib
import io
import json
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from docsearch import history

ROOT = Path(__file__).resolve().parents[1]
REAL_JSON = ROOT / "docs" / "history" / "history.json"
SVG_NS = "http://www.w3.org/2000/svg"


def pipeline_stages() -> list[dict]:
    return [{"stage": f"{i} Stage", "component": "component", "version": "version",
             "params": "-", "role": "role"} for i in range(1, 19)]


def fixture() -> dict:
    row = lambda rid, grade, secs, hand: {"id": rid, "category": "cat-a", "difficulty": "easy",
                                          "grade": grade, "seconds": secs, "hand": hand}
    return {
        "schema_version": 1,
        "as_of": "2000-01-01",
        "project": "fixture project",
        "default": {"llm": "model-x", "ocr": "engine-y", "top_k": 12, "seed": 0, "facts": False,
                    "headline": "fixture headline", "runtime": "fixture runtime",
                    "hand_score": "1 of 2 correct", "caveat": "fixture caveat",
                    "measured": [{"scope": "fixture", "hand": "1 / 0 / 1", "seconds": "fixture timing"}],
                    "pipeline": pipeline_stages()},
        "best": {"label": "fixture best", "hand": "1 / 0 / 1", "caveat": "fixture caveat",
                 "headline": "fixture headline", "pipeline": pipeline_stages(),
                 "comparison": [
                     {"config": "A", "reader": "model-x", "where": "machine-z", "facts": "off", "hand": "1 / 0 / 1"},
                     {"config": "B", "reader": "model-x", "where": "machine-y", "facts": "on", "hand": "1 / 0 / 1"},
                 ]},
        "benchmark": {"version": "1.4", "total": 2,
                      "questions": [{"id": q, "category": "cat-a", "difficulty": "easy"}
                                    for q in ("Q001", "Q002")],
                      "revisions": {"Q002": {"kind": "wording", "since": "1.4"}}},
        "retained40": {"ids": ["Q001", "Q002"], "note": "fixture retained set"},
        "experiments": [{
            "id": "exp-one", "title": "Experiment one", "date": "2000-01-02", "status": "done",
            "purpose": "p", "method": "m", "dataset": "d", "models": ["model-x"],
            "configuration": ["c"], "environment": "e", "duration": "1 s",
            "results": {"columns": ["a", "b"], "rows": [["1", "2"]]},
            "judgement": "j", "caveats": ["k"], "artifacts": ["run-a"],
        }],
        "runs": [{
            "run": "run-a", "label": "Run A", "experiment": "exp-one", "model": "model-x",
            "benchmark_version": "1.4",
            "machine": "machine-z", "dataset": "dataset-d", "status": "done", "config": "cfg",
            "hand": [{"scope": "all", "correct": 1, "partial": 0, "wrong": 1, "source": "fixture"}],
            "notes": "n", "grid": True, "expected": 3, "appended_questions": ["Q002"],
            "per_question": [row("Q001", "pass", 10.0, "correct"), row("Q002", "fail", 20.0, "wrong")],
        }],
        "models": [{"id": "model-x", "name": "Model X", "role": "answer", "size": "1B",
                    "where": "here", "status": "tested", "verdict": "ok", "kind": "llm"}],
        "machines": [{"id": "machine-z", "name": "Box", "hardware": "cpu", "notes": ""}],
        "datasets": [{"id": "dataset-d", "name": "Fixture set", "description": "neutral"}],
        "milestones": [{"date": "2000-01-01", "commit": "abc1234", "title": "start"}],
        "not_tested": [{"name": "Other", "role": "r", "protocol": "p", "priority": "low"}],
        "findings": ["f"],
        "caveats": ["c"],
        "open_items": ["o"],
        "discarded_questions": [{"id": "Q160", "reason": "fixture"}],
    }


def embedded_detail(page: str) -> dict:
    start = page.index('id="qdetail">') + len('id="qdetail">')
    return json.loads(page[start:page.index("</script>", start)])


def private_inputs(tmp: Path, question: str = "FIXTURE QUESTION TEXT") -> tuple[Path, Path, Path]:
    curated = tmp / "curated.json"
    curated.write_text(json.dumps(fixture(), ensure_ascii=False), encoding="utf-8")
    benchmark = tmp / "benchmark.json"
    benchmark.write_text(json.dumps({"基準資訊": {}, "題目": [
        {"編號": "Q001", "類別": "cat-a", "難度": "easy", "問題": question, "答案": "FIXTURE REFERENCE TEXT"},
        {"編號": "Q002", "類別": "cat-a", "難度": "easy", "問題": "FIXTURE SECOND", "答案": "FIXTURE SECOND REF"},
    ]}, ensure_ascii=False), encoding="utf-8")
    bench = tmp / "bench"
    (bench / "run-a").mkdir(parents=True)
    rows = [
        {"id": "Q001", "grade": "pass", "seconds": 10.0, "reference": "FIXTURE REFERENCE TEXT",
         "answer": "FIXTURE ENGINE ANSWER\ndrawing#153, drawing#391"},
        {"id": "Q002", "grade": "fail", "seconds": 20.0, "reference": "FIXTURE SECOND REF",
         "answer": "FIXTURE SECOND ANSWER"},
    ]
    (bench / "run-a" / "results.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return curated, benchmark, bench


class HistoryTests(unittest.TestCase):
    def test_clean_answer_citations_and_cap(self):
        for citation in ("sys#388, sys#368", "drawing#153,drawing#391"):
            with self.subTest(citation=citation):
                self.assertEqual(history.clean_answer(f"Answer\n  {citation}  "), "Answer")
        self.assertEqual(history.clean_answer("Answer with sys#388"), "Answer with sys#388")
        self.assertEqual(history.clean_answer("x" * 3001 + "\nsys#388"), "x" * 3000 + " [cut]")

    def test_clean_answer_long_mixed_line(self):
        fragment = "依據: 初沉池(1-3) H=3.5m 4°PVC,通氧管×1支 sys#371 "
        line = (fragment * (12000 // len(fragment) + 1))[:12000]
        started = time.perf_counter()
        result = history.clean_answer(line)
        self.assertLess(time.perf_counter() - started, 1)
        self.assertEqual(result, line[:3000] + " [cut]")

    def test_model_kind_and_done_dates_are_validated(self):
        data = fixture()
        data["experiments"][0]["date"] = "not recorded"
        self.assertTrue(any("date" in error for error in history.validate(data)))
        data = fixture()
        del data["models"][0]["kind"]
        self.assertTrue(any("kind" in error for error in history.validate(data)))
        data["models"][0]["kind"] = "invalid"
        self.assertTrue(any("kind" in error for error in history.validate(data)))

    def test_order_and_machine_timing(self):
        data = fixture()
        e = data["experiments"][0]
        data["experiments"] = [dict(e, id="two", title="2. Two"), dict(e, id="one", title="1. One"),
                               dict(e, id="z", title="Z", date="queued", status="queued"),
                               dict(e, id="a", title="A", date="queued", status="queued")]
        data["runs"][0]["experiment"] = "one"
        data["machines"].append(dict(data["machines"][0], id="machine-y", name="Other"))
        data["runs"].append(dict(data["runs"][0], run="run-b", machine="machine-y",
                                 config="workers=3", per_question=[dict(data["runs"][0]["per_question"][0], seconds=30)]))
        page = history.render(data)
        timeline = page.split('id="timeline"')[1].split('id="leaderboard"')[0]
        self.assertLess(timeline.index("#exp-a"), timeline.index("#exp-z"))
        experiments = page.split('id="experiments"')[1].split('id="heatgrid"')[0]
        self.assertLess(experiments.index('id="exp-one"'), experiments.index('id="exp-two"'))
        models = page.split('id="models"')[1].split('id="findings"')[0]
        self.assertIn("machine-z: 15", models)
        self.assertIn("machine-y: 30", models)
        self.assertIn("3 in flight", models)
        for option in ("All (1)", "LLM (1)", "OCR (0)", "Reranker (0)", "Embedding (0)"):
            self.assertIn(option, models)

    def test_leaderboard_and_model_default_order(self):
        data = fixture()
        base = data["runs"][0]
        data["runs"].append(dict(base, run="better", label="Better",
                                 per_question=[dict(row, hand="correct") for row in base["per_question"]]))
        model = data["models"][0]
        data["models"] = [dict(model, id="ocr", name="A OCR", kind="ocr"),
                          dict(model, id="queued", name="A queued", status="queued"), model]
        page = history.render(data)
        leader = page.split('id="leaderboard"')[1].split('id="comparisons"')[0]
        self.assertLess(leader.index(">Better</a>"), leader.index(">Run A</a>"))
        models = page.split('id="models"')[1].split('id="findings"')[0]
        self.assertLess(models.index("Model X"), models.index("A queued"))
        self.assertLess(models.index("A queued"), models.index("A OCR"))

    def test_comparisons_dated_newest_then_undated_in_file_order(self):
        data = fixture()
        base = {"a_run": None, "b_run": None, "differs": ["reader"], "same": [],
                "verdict": "", "verdict_kind": "tooling"}
        data["comparisons"] = [dict(base, title="Undated A"), dict(base, title="Old", date="2020-01-01"),
                               dict(base, title="New", date="2021-01-01"), dict(base, title="Undated B")]
        section = history.render(data).split('id="comparisons"')[1].split('id="experiments"')[0]
        self.assertLess(section.index("New"), section.index("Old"))
        self.assertLess(section.index("Old"), section.index("Undated A"))
        self.assertLess(section.index("Undated A"), section.index("Undated B"))

    def test_grid_separates_versions_and_uses_version_totals(self):
        data = fixture()
        current = data["runs"][0]
        current["per_question"] = [current["per_question"][0]]
        old = {**current, "run": "old-run", "benchmark_version": "1.3",
               "per_question": [fixture()["runs"][0]["per_question"][1]]}
        data["runs"].append(old)
        page = history.render(data)
        self.assertIn('<label for="grid-version">Benchmark version</label>', page)
        self.assertIn('<option value="1.3">v1.3</option>', page)
        self.assertIn('<option value="1.4" selected>v1.4 (current)</option>', page)
        sections = dict(re.findall(r'<div class="version-grid" data-version="([^"]+)"(?: hidden)?>(.*?)</table>', page, re.S))
        self.assertEqual(set(sections), {"1.3", "1.4"})
        self.assertIn("old-run", sections["1.3"])
        self.assertNotIn("run-a", sections["1.3"])
        self.assertIn('data-q="Q002"', sections["1.3"])
        self.assertNotIn('data-q="Q001"', sections["1.3"])
        self.assertNotIn("g-legacy", sections["1.3"])
        self.assertIn("run-a", sections["1.4"])
        self.assertNotIn("old-run", sections["1.4"])
        self.assertIn('data-q="Q001"', sections["1.4"])
        self.assertNotIn('data-q="Q002"', sections["1.4"])
        self.assertIn("tested by at least one run: 1 of 2 questions", sections["1.3"])
        self.assertNotIn("FIXTURE QUESTION TEXT", page)
        self.assertNotIn('id="grid-version"', history.render(fixture()))

    def test_version_options_sort_numerically_and_include_non_grid_runs(self):
        data = fixture()
        base = data["runs"][0]
        data["runs"].extend([{**base, "run": "earliest", "benchmark_version": "1", "grid": False},
                             {**base, "run": "middle", "benchmark_version": "1.2", "grid": False},
                             {**base, "run": "latest", "benchmark_version": "1.10", "grid": False}])
        page = history.render(data)
        options = re.findall(r'<option value="([^"]+)"(?: selected)?>v[^<]+</option>', page)
        self.assertEqual(options, ["1", "1.2", "1.4", "1.10"])
        self.assertIn('<option value="1.10" selected>v1.10 (current)</option>', page)

    def test_comparisons_use_common_hand_grades_and_exclude_legacy(self):
        data = fixture()
        a = data["runs"][0]
        b = dict(a, run="run-b", label="Run B", benchmark_version="1.3",
                 per_question=[dict(a["per_question"][0], hand="wrong"),
                               dict(a["per_question"][1], hand="correct")])
        data["runs"].append(b)
        data["comparisons"] = [
            {"id": "pair", "title": "Compare?", "a_run": "run-a", "b_run": "run-b",
             "differs": ["seed"], "same": ["reader"], "verdict": "unclear",
             "verdict_kind": "inconclusive"},
            {"id": "tool", "title": "Tool?", "a_run": None, "b_run": None,
             "differs": ["engines"], "same": ["dataset"], "verdict": "tooling",
             "verdict_kind": "tooling"},
        ]
        page = history.render(data)
        section = page[page.index('id="comparisons"'):page.index('id="experiments"')]
        self.assertIn("common questions: 1", section)
        self.assertIn("1 / 0 / 0", section)
        self.assertIn("0 / 0 / 1", section)
        self.assertIn("Q001 / none", section)
        self.assertIn("on its own set", section)
        self.assertIn("verdict-inconclusive", section)
        self.assertIn("verdict-tooling", section)
        self.assertNotIn("FIXTURE QUESTION TEXT", section)

    def test_fixture_and_real_json_validate(self):
        self.assertEqual(history.validate(fixture()), [])
        self.assertEqual(history.validate(json.loads(REAL_JSON.read_text(encoding="utf-8"))), [])

    def test_validation_rejects_missing_fields_and_forbidden_keys(self):
        data = fixture()
        del data["experiments"][0]["purpose"]
        self.assertTrue(any("purpose" in e for e in history.validate(data)))
        data = fixture()
        data["runs"][0]["per_question"][0]["answer"] = "text"
        self.assertTrue(any("forbidden" in e for e in history.validate(data)))

    def test_every_section_is_collapsed_details_except_overview(self):
        page = history.render(fixture())
        self.assertIn('<section id="overview"', page)
        for anchor, _ in history.NAV[1:]:
            self.assertRegex(page, rf'<details class="section" id="{anchor}">')
        self.assertNotIn(" open>", page)
        self.assertEqual(page.count("<details"), page.count("</details>"))

    def test_no_external_requests_and_no_placeholder_left(self):
        page = history.render(fixture())
        urls = set(re.findall(r"https?://[^\s\"'<>)]+", page))
        self.assertTrue(urls <= {SVG_NS}, urls)
        self.assertNotRegex(page, r"<(script|link|img)[^>]*\b(src|href)=\"https?:")
        self.assertNotIn(history.PLACEHOLDER, page)

    def test_real_json_renders_with_only_whitelisted_row_fields(self):
        data = json.loads(REAL_JSON.read_text(encoding="utf-8"))
        for run in data["runs"]:
            for row in run["per_question"]:
                self.assertIn("hand", row)
                self.assertLessEqual(set(row), set(history.ROW_FIELDS) | {"hand"})
        page = history.render(data)
        self.assertIn("Testing and benchmarking history", page)

    def test_read_bench_ignores_reference_and_answer_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = Path(tmp)
            (bench / "run-a").mkdir()
            (bench / "run-a" / "results.jsonl").write_text(json.dumps({
                "id": "Q001", "類別": "cat-a", "難度": "easy", "grade": "pass", "seconds": 1.26,
                "reference": "NEUTRAL-REF", "answer": "NEUTRAL-ANS"}, ensure_ascii=False) + "\n",
                encoding="utf-8")
            (bench / "run-a" / "summary.md").write_text("Config: fixture-config\n", encoding="utf-8")
            found = history.read_bench(bench)
        self.assertEqual(set(found), {"run-a"})
        self.assertEqual(found["run-a"]["config"], "fixture-config")
        row = found["run-a"]["per_question"][0]
        self.assertLessEqual(set(row), set(history.ROW_FIELDS) | {"hand"})
        self.assertEqual(row["seconds"], 1.3)
        self.assertNotIn("NEUTRAL", json.dumps(found, ensure_ascii=False))

    def test_hand_summary_counts_and_marks_best(self):
        def hand_run(name, labels):
            rows = [{"id": q, "category": "cat-a", "difficulty": "easy", "grade": "pass",
                     "seconds": 1.0, "hand": h} for q, h in labels]
            return {**fixture()["runs"][0], "run": name, "appended_questions": [], "per_question": rows}
        data = fixture()
        data["runs"] = [hand_run("run-a", [("Q001", "correct"), ("Q002", "wrong")]),
                        hand_run("run-b", [("Q001", "correct"), ("Q002", "partial")]),
                        hand_run("run-c", [("Q001", "correct"), ("Q002", "partial")])]
        summary = history.hand_summary(data)
        self.assertEqual(summary["run-a"]["counts"], {"scope": 2, "correct": 1, "partial": 0, "wrong": 1})
        self.assertEqual(summary["run-b"]["counts"], {"scope": 2, "correct": 1, "partial": 1, "wrong": 0})
        self.assertIsNone(summary["run-a"]["best"])
        self.assertIsNotNone(summary["run-b"]["best"])
        self.assertIsNotNone(summary["run-c"]["best"])

    def test_legacy_rows_are_excluded_from_v14_counts(self):
        data = fixture()
        data["runs"][0]["benchmark_version"] = "1.3"
        summary = history.hand_summary(data)["run-a"]
        self.assertEqual(summary["counts"], {"scope": 1, "correct": 1, "partial": 0, "wrong": 0})
        self.assertIn("old wording", history.render(data))

    @unittest.skipUnless(shutil.which("node"), "Node.js is required to exercise the page script")
    def test_question_detail_counts_only_comparable_tested_results(self):
        data = fixture()
        base = data["runs"][0]
        def run(name, version, hand):
            rows = [] if hand is None else [{**base["per_question"][1], "hand": hand}]
            return {**base, "run": name, "label": name, "benchmark_version": version,
                    "per_question": rows}
        data["runs"] = [run("current-correct", "1.4", "correct"),
                        run("current-wrong", "1.4", "wrong"),
                        run("old-correct", "1.3", "correct"),
                        run("not-tested", "1.4", None)]
        page = history.render(data)
        script = page.rsplit("<script>", 1)[1].split("</script>", 1)[0]
        harness = """
const detail = {textContent: JSON.stringify(DATA)};
const panel = {focus() {}, addEventListener() {}};
const tip = {};
let click;
const grid = {addEventListener(type, fn) { if (type === "click") click = fn; }};
const selector = {value: "1.4", addEventListener(type, fn) { this.change = fn; }};
const grids = [{hidden: false, getAttribute() { return "1.4"; }},
               {hidden: true, getAttribute() { return "1.3"; }}];
global.document = {
  querySelectorAll(s) { return s === "table.grid" ? [grid] : s === ".version-grid" ? grids : []; },
  querySelector() { return grid; },
  getElementById(id) { return {qdetail: detail, qpanel: panel, qtip: tip, "grid-version": selector}[id]; },
  addEventListener() {}
};
global.window = {addEventListener() {}};
SCRIPT
const target = {getAttribute(name) { return name === "data-q" ? "Q002" : null; },
                hasAttribute() { return false; }};
click({target: {closest() { return target; }}});
console.log(panel.innerHTML);
selector.value = "1.3";
selector.change();
click({target: {closest() { return target; }}});
console.log("OLD VIEW", panel.innerHTML, grids[0].hidden, grids[1].hidden);
""".replace("DATA", json.dumps(embedded_detail(page))).replace("SCRIPT", script)
        result = subprocess.run(["node", "-e", harness], capture_output=True, text=True, check=True)
        self.assertIn("v1.4 comparable results: hand correct in 1 of 2", result.stdout)
        self.assertNotIn("old-correct", result.stdout.split("OLD VIEW")[0])
        self.assertIn("v1.3 comparable results: hand correct in 1 of 1", result.stdout)
        self.assertIn("old-correct", result.stdout.split("OLD VIEW")[1])
        self.assertIn("true false", result.stdout)
        self.assertNotIn("answered under benchmark v1.3", result.stdout)
        self.assertIn("not run", result.stdout)

    def test_best_requires_90_percent_and_uses_correct_percentage(self):
        data = fixture()
        questions = [{"id": f"Q{i:03}", "category": "c", "difficulty": "d"} for i in range(1, 11)]
        data["benchmark"].update(total=10, questions=questions, revisions={})
        def run(name, labels):
            return {**data["runs"][0], "run": name, "appended_questions": [],
                    "per_question": [{**q, "grade": "pass", "seconds": 1, "hand": h}
                                     for q, h in zip(questions, labels)]}
        data["runs"] = [run("short", ["correct"] * 8),
                        run("nine", ["correct"] * 8 + ["partial"]),
                        run("full", ["correct"] * 8 + ["wrong"] * 2),
                        run("tie", ["correct"] * 8 + ["partial"])]
        result = history.hand_summary(data)
        self.assertIsNone(result["short"]["best"])
        self.assertIsNone(result["full"]["best"])
        self.assertIsNotNone(result["nine"]["best"])
        self.assertIsNotNone(result["tie"]["best"])
        page = history.render(data)
        self.assertIn("88.9%", page)
        self.assertIn("80.0%", page)

    def test_outside_and_untested_questions_are_not_counted(self):
        data = fixture()
        data["runs"][0]["per_question"].append(
            {"id": "Q160", "category": "c", "difficulty": "d", "grade": "pass",
             "seconds": 1, "hand": "correct"})
        data["benchmark"]["questions"].append({"id": "Q003", "category": "c", "difficulty": "d"})
        data["benchmark"]["total"] = 3
        self.assertEqual(history.validate(data), [])
        self.assertEqual(history.hand_summary(data)["run-a"]["counts"]["scope"], 2)
        page = history.render(data)
        self.assertIn("rows outside v1.4: Q160", page)
        self.assertIn("untested 1", page)
        self.assertNotIn('data-q="Q003"', page)
        self.assertIn('2 questions</span>', page)

    def test_grid_only_includes_questions_tested_by_displayed_runs(self):
        data = fixture()
        data["runs"][0]["benchmark_version"] = "1.3"
        data["runs"][0]["per_question"] = [data["runs"][0]["per_question"][1]]
        data["runs"].append({**data["runs"][0], "run": "hidden", "grid": False,
                             "per_question": [fixture()["runs"][0]["per_question"][0]]})
        page = history.render(data)
        grid = page.split('<table class="grid">', 1)[1].split("</table>", 1)[0]
        self.assertNotIn('data-q="Q001"', grid)
        self.assertIn('data-q="Q002"', grid)
        self.assertIn("g-legacy", grid)
        self.assertNotIn("Category", grid)
        self.assertIn("1 questions</span>", page)
        self.assertIn("tested by at least one run: 1 of 2 questions", page)

    def test_leaderboard_marks_dataset_winners_not_automatic_grades(self):
        data = fixture()
        base = data["runs"][0]
        data["runs"].append({**base, "run": "run-b", "label": "Run B",
                             "per_question": [{**row, "grade": "fail", "hand": "correct"}
                                              for row in base["per_question"]]})
        page = history.render(data)
        leaderboard = page.split('id="leaderboard"', 1)[1].split('id="experiments"', 1)[0]
        winner = next(row for row in leaderboard.split("</tr>") if "run-b" in row)
        loser = next(row for row in leaderboard.split("</tr>") if "run-a" in row)
        self.assertIn("Best measured on Fixture set", winner)
        self.assertNotIn("b-best", loser)

    def test_validation_checks_hand_label_values_and_coverage(self):
        data = fixture()
        data["runs"][0]["per_question"][0]["hand"] = "partial "
        self.assertTrue(any("bad hand label" in e for e in history.validate(data)))
        data = fixture()
        del data["runs"][0]["per_question"][1]["hand"]
        self.assertTrue(any("hand labels on 1 of 2" in e for e in history.validate(data)))

    def test_metrics_exclude_appended_questions(self):
        m = history.metrics(fixture()["runs"][0])
        self.assertEqual((m["n"], m["pass"], m["fail"], m["expected"], m["appended"]), (1, 1, 0, 3, 1))
        self.assertEqual(m["pct"], 100.0)

    def test_default_build_embeds_no_question_or_answer_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            curated, _, bench = private_inputs(Path(tmp))
            out = Path(tmp) / "public.html"
            history.build(curated, bench, out)
            page = out.read_text(encoding="utf-8")
        self.assertFalse(embedded_detail(page)["text"])
        for secret in ("FIXTURE QUESTION TEXT", "FIXTURE REFERENCE TEXT", "FIXTURE ENGINE ANSWER", "drawing#153"):
            self.assertNotIn(secret, page)

    def test_benchmark_build_embeds_question_reference_and_engine_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            curated, benchmark, bench = private_inputs(Path(tmp))
            out = Path(tmp) / "private.html"
            history.build(curated, bench, out, benchmark)
            page = out.read_text(encoding="utf-8")
        detail = embedded_detail(page)
        self.assertTrue(detail["text"])
        q = detail["questions"]["Q001"]
        self.assertEqual((q["question"], q["reference"]), ("FIXTURE QUESTION TEXT", "FIXTURE REFERENCE TEXT"))
        self.assertEqual(q["results"][0]["answer"], "FIXTURE ENGINE ANSWER")
        self.assertNotIn("drawing#153", page)
        self.assertIn("Reference:", page)
        self.assertIn("Engine answer", page)

    def test_benchmark_build_warns_and_refuses_docs_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            curated, benchmark, bench = private_inputs(Path(tmp))
            args = ["--curated", str(curated), "--bench", str(bench), "--benchmark", str(benchmark)]
            refused = ROOT / "docs" / "history-refusal-check.html"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(history.main(args + ["--out", str(refused)]), 2)
            self.assertFalse(refused.exists())
            out = Path(tmp) / "ok.html"
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(history.main(args + ["--out", str(out)]), 0)
            self.assertIn("do not commit or publish", err.getvalue())
            self.assertIn("FIXTURE QUESTION TEXT", out.read_text(encoding="utf-8"))

    def test_embedded_json_survives_script_close_and_quotes(self):
        hostile = 'FIXTURE </script><img src=x onerror="alert(1)"> & "quoted" <!-- end'
        with tempfile.TemporaryDirectory() as tmp:
            curated, benchmark, bench = private_inputs(Path(tmp), question=hostile)
            out = Path(tmp) / "private.html"
            history.build(curated, bench, out, benchmark)
            page = out.read_text(encoding="utf-8")
        self.assertEqual(page.count("</script>"), page.count("<script"))
        self.assertEqual(embedded_detail(page)["questions"]["Q001"]["question"], hostile)

    def test_grid_marks_not_run_cells_non_interactive(self):
        data = fixture()
        data["runs"].append({**data["runs"][0], "run": "run-b", "label": "Run B",
                             "per_question": [{"id": "Q001", "category": "cat-a", "difficulty": "easy",
                                               "grade": "pass", "seconds": 11.0, "hand": "correct"}]})
        page = history.render(data)
        self.assertIn('<td class="g g-none"></td>', page)
        self.assertEqual(page.count('data-q="Q002" data-r='), 1)
        self.assertIsNone(embedded_detail(page)["questions"]["Q002"]["results"][1])

    def test_real_overview_cards_have_full_pipeline_in_details(self):
        page = history.render(json.loads(REAL_JSON.read_text(encoding="utf-8")))
        self.assertEqual(page.count("Full pipeline (18 stages)"), 2)
        block = re.search(r'<details class="sub"><summary>Full pipeline \(18 stages\)</summary>'
                          r'<div class="wrap"><table class="pipeline">', page)
        self.assertIsNotNone(block)
        self.assertEqual(len(re.findall(r'<table class="pipeline">', page)), 2)
        self.assertIn('<table class="compare">', page)
        self.assertIn("<mark>", page)

    def test_real_default_card_has_no_benchmark_seconds(self):
        page = history.render(json.loads(REAL_JSON.read_text(encoding="utf-8")))
        default_card = page.split("<h3>Current default</h3>")[1].split("<h3>Best measured</h3>")[0]
        self.assertIn("Mac timing: see the pipeline trace page", default_card)
        self.assertIn("Mac mini", default_card)
        self.assertNotRegex(default_card, r"\d s\b|\d s<")

    def test_real_retained_set_and_discarded_questions(self):
        data = json.loads(REAL_JSON.read_text(encoding="utf-8"))
        self.assertIn("Q162", data["retained40"]["ids"])
        self.assertNotIn("Q160", data["retained40"]["ids"])
        self.assertEqual({d["id"] for d in data["discarded_questions"]}, {"Q160", "Q161"})


if __name__ == "__main__":
    unittest.main()
