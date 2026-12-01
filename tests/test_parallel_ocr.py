"""Parallel VLM path (DOCSEARCH_VLM_WORKERS > 1): the lines equal the serial path's, PP-OCR of pending pages overlaps,
and a worker error fails the ingest and leaves no worker process behind. Fake engines only: no model, no network."""
from __future__ import annotations

import contextlib
import io
import json
import multiprocessing
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from docsearch import config, engines, ocr_ingest, table_reread

W, H = 1300, 700   # with the 640 px grid and overlap 120 that is 3 x 2 tiles, origins at multiples of 520
TILE_ORIGINS = [(x, y) for y in (0, 520) for x in (0, 520, 1040)]


def page_image(path: Path, page_id: int) -> None:
    """Pixel (x, y) = (x % 256, y % 256, page_id), so the top-left pixel of every tile names that tile."""
    arr = np.zeros((H, W, 3), np.uint8)
    arr[..., 0] = np.arange(W) % 256
    arr[..., 1] = (np.arange(H) % 256)[:, None]
    arr[..., 2] = page_id
    Image.fromarray(arr).save(path)


class FakeFast:
    """PP-OCR stand-in: two unsure lines per tile, so every tile goes to the VLM. A barrier, if given, is waited on by the
    first call only, which shows that two pages are in PP-OCR at the same time."""
    tile, overlap = 640, 120

    def __init__(self, barrier: threading.Barrier | None = None):
        self.barrier = barrier

    def spot(self, crop):
        if self.barrier is not None:
            self.barrier.wait()
            self.barrier = None
        return [("junk", (10, 10, 20, 20), 0.5), ("junk", (30, 30, 40, 40), 0.5)]


class FakeSlow:
    """HunyuanOCR stand-in: the text is the top-left pixel of the tile it reads."""

    def spot(self, crop):
        return [("%d-%d-%d" % crop.getpixel((0, 0)), (0, 0, 10, 10), None)]


class FailingSlow:
    def spot(self, crop):
        raise RuntimeError("tile failed")


def ingest_into(work: Path, paths, workers: int, slow, fast=FakeFast) -> list[Path]:
    """Runs ocr_ingest.ingest on the fakes. `slow` is the factory the worker processes build their VLM from."""
    with mock.patch.object(config, "OCR_DIR", work / "ocr"), mock.patch.object(config, "OCR_ENGINE", "hybrid"), \
            mock.patch.object(config, "VLM_WORKERS", workers), \
            mock.patch.dict(engines.REGISTRY, {"ppocrv6-m-u20": fast, "hunyuan": slow}), \
            mock.patch.object(table_reread, "reread", lambda page, engine, lines, name: lines), \
            contextlib.redirect_stdout(io.StringIO()):
        return ocr_ingest.ingest(paths, slow_factory=slow)


class ParallelOcr(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.paths = [self.root / "a.png", self.root / "b.png"]
        page_image(self.paths[0], 1)
        page_image(self.paths[1], 2)

    def tearDown(self):
        self._tmp.cleanup()

    @staticmethod
    def lines_of(outs):
        return [json.loads(Path(o).read_text(encoding="utf-8"))["lines"] for o in outs]

    def test_same_lines_as_serial_path(self):
        serial = ingest_into(self.root / "serial", self.paths, 1, FakeSlow)
        parallel = ingest_into(self.root / "parallel", self.paths, 2, FakeSlow)
        self.assertEqual(self.lines_of(serial), self.lines_of(parallel))
        vlm = {l["text"] for l in self.lines_of(parallel)[0] if l.get("src") == "vlm"}
        self.assertEqual(vlm, {f"{x % 256}-{y % 256}-1" for x, y in TILE_ORIGINS})

    def test_timing_records_each_stage_per_page(self):
        ingest_into(self.root / "parallel", self.paths, 2, FakeSlow)
        timing = json.loads((self.root / "parallel" / "timing.json").read_text(encoding="utf-8"))
        for doc in ("a", "b"):
            self.assertLessEqual({"pp_ocr", "vlm_reread", "seam_merge"}, set(timing[doc]))

    def test_pp_ocr_of_both_pages_runs_at_once(self):
        barrier = threading.Barrier(2, timeout=30)   # a serial run would break it on the first tile
        ingest_into(self.root / "overlap", self.paths, 2, FakeSlow, fast=lambda: FakeFast(barrier))

    def test_worker_error_fails_ingest_and_leaves_no_worker(self):
        with self.assertRaisesRegex(RuntimeError, "tile failed"):
            ingest_into(self.root / "failing", self.paths, 2, FailingSlow)
        self.assertEqual(multiprocessing.active_children(), [])


if __name__ == "__main__":
    unittest.main()
