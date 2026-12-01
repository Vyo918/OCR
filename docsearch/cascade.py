"""PP-OCR on the whole page, a VLM only where PP-OCR is unsure.

Why (MODEL_SELECTION.md): PP-OCRv6 is fast, has the best digit accuracy and never invents text, but it garbles the tiny coloured
pipe labels (`4"PVC連通管x1支(壁上方)` -> `4PvC延载警x1文(信上方)`); HunyuanOCR reads those labels best but needs ~15 s per
640 px tile and is weak on tables and formulas. The recogniser's own line confidence tells the two situations apart (garbled
labels score 0.58-0.73, correct ones 0.83-0.97), so:

  1. PP-OCR reads every tile of the page -> lines with a confidence score.
  2. VLM tiles that hold >= `min_lines` lines below `min_score` are re-read by the VLM.
  3. Arbitration per VLM line: no PP-OCR line under it -> add it (PP-OCR missed the text); only unsure PP-OCR lines
     under it -> replace them; a confident PP-OCR line under it -> keep PP-OCR, drop the VLM line.
"""
from __future__ import annotations

import multiprocessing
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

from PIL import Image

from . import config, progress, timing
from .device import empty_cache
from .engines import make
from .ocr_ingest import ingest_image, inside, iou, merge_overlap, read_page, tiles

# Share of a page's OCR time spent in the PP-OCR pass; measured once on an RTX 3060 (139 of 210 s; the rest is the
# VLM load plus re-reads). Only shapes the progress bar, never the OCR result.
PASS1_SHARE = .65


def looped(text: str) -> bool:
    """A VLM stuck in a repetition loop writes the same few characters over and over."""
    return len(text) >= 12 and len(set(text.replace(" ", ""))) <= max(2, len(text) // 8)


class VlmPool:
    """`workers` processes, each holding one slow VLM built by `factory` once. Tiles of every page queue here in
    submission order. Each result is (start, found, end) on the wall clock, so a page's VLM span can be timed."""

    def __init__(self, factory, workers: int):
        self._ex = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_init_worker, initargs=(factory,))

    def submit(self, crop: Image.Image):
        return self._ex.submit(_spot_tile, crop)

    def close(self):
        self._ex.shutdown(wait=True, cancel_futures=True)


_slow = None   # the worker process's VLM, set by _init_worker


def _init_worker(factory):
    global _slow
    _slow = factory()


def _spot_tile(crop: Image.Image):
    start = time.time()
    found = _slow.spot(crop)
    return start, found, time.time()



class Cascade:
    pool = None   # class default for instances built without __init__ (the batch tests do that)
    def __init__(self, fast: str = "ppocrv6-m-u20", slow: str = "hunyuan", min_score: float = 0.75, min_lines: int = 2, pool=None):
        self.fast, self._slow_name = make(fast), slow
        self.slow = None                      # loaded on first use: pages PP-OCR reads confidently never touch the GPU model
        self.min_score, self.min_lines = min_score, min_lines
        self.tile, self.overlap = self.fast.tile, self.fast.overlap
        self.stats: dict = {}
        self.pool = pool   # a VlmPool when DOCSEARCH_VLM_WORKERS > 1: tiles go to its processes and self.slow stays unloaded

    def read_page(self, page: Image.Image, name: str = "", limit: int | None = None, on_tile=None,
                  on_fraction=None) -> list[dict]:
        t0 = time.time()
        W, H = page.size
        base = read_page(page, self.fast, name, limit, on_tile=(
            lambda n, total, lines: on_fraction(PASS1_SHARE * n / total) if on_fraction and total else None))
        shaky = [l for l in base if l.get("score", 1.0) < self.min_score]
        grid = list(tiles(W, H, 640, 120))   # the geometry HunyuanOCR was benchmarked with
        todo = []
        for t in grid:
            n = sum(t[0] <= (l["bbox"][0] + l["bbox"][2]) / 2 < t[2] and t[1] <= (l["bbox"][1] + l["bbox"][3]) / 2 < t[3] for l in shaky)
            if n >= self.min_lines:
                todo.append(t)
        self.stats = {"pp_lines": len(base), "unsure_lines": len(shaky), "vlm_tiles": len(todo), "grid_tiles": len(grid),
                      "pp_seconds": round(time.time() - t0)}
        print(f"  [{name}] cascade: {len(base)} PP-OCR lines, {len(shaky)} below {self.min_score} -> VLM re-reads {len(todo)} of {len(grid)} tiles "
              f"(PP-OCR {self.stats['pp_seconds']}s)", flush=True)
        if not todo:
            if on_fraction:
                on_fraction(1.0)
            return base
        if on_fraction:
            on_fraction(PASS1_SHARE)
        if self.pool is not None:
            vlm = self._spot_pooled(page, name, todo, on_tile, on_fraction)
        else:
            with timing.stage(config.OCR_DIR.parent, name, "vlm_reread"):
                if self.slow is None:
                    self.slow = make(self._slow_name)
                vlm: list[dict] = []
                batched = config.VLM_BATCH > 1 and hasattr(self.slow, "spot_batch")
                step = config.VLM_BATCH if batched else 1
                for start in range(0, len(todo), step):
                    group = todo[start:start + step]
                    for (x0, y0, _, _), found in zip(group, self._spot_group([page.crop(t) for t in group], batched)):
                        for text, (a, b, c, d), _ in found:
                            if not looped(text):
                                vlm.append({"doc": name, "text": text, "bbox": [round(x0 + a), round(y0 + b), round(x0 + c), round(y0 + d)]})
                    n = start + len(group)
                    if on_tile:
                        on_tile(n, len(todo), len(vlm))
                    if on_fraction:
                        on_fraction(PASS1_SHARE + (1 - PASS1_SHARE) * n / len(todo))
        with timing.stage(config.OCR_DIR.parent, name, "seam_merge"):
            out = self.arbitrate(base, merge_overlap(vlm))
        self.stats["seconds"] = round(time.time() - t0)
        return out

    def _spot_group(self, crops: list[Image.Image], batched: bool) -> list[list]:
        if not batched:
            return [self.slow.spot(c) for c in crops]
        try:
            return self.slow.spot_batch(crops)
        except Exception as e:   # e.g. out of memory on MPS: this group goes one tile at a time
            print(f"  batched VLM call on {len(crops)} tiles failed ({e!r}); re-reading them one at a time", flush=True)
            empty_cache()
            return [self.slow.spot(c) for c in crops]

    def _spot_pooled(self, page: Image.Image, name: str, todo: list, on_tile, on_fraction) -> list[dict]:
        """Tiles go to the shared VLM pool. Results are read in tile order, so the lines are those of the serial path."""
        futures = [self.pool.submit(page.crop(t)) for t in todo]
        vlm: list[dict] = []
        spans = []
        for n, ((x0, y0, _, _), future) in enumerate(zip(todo, futures), 1):
            start, found, end = future.result()
            spans.append((start, end))
            for text, (a, b, c, d), _ in found:
                if not looped(text):
                    vlm.append({"doc": name, "text": text, "bbox": [round(x0 + a), round(y0 + b), round(x0 + c), round(y0 + d)]})
            if on_tile:
                on_tile(n, len(todo), len(vlm))
            if on_fraction:
                on_fraction(PASS1_SHARE + (1 - PASS1_SHARE) * n / len(todo))
        timing.record(config.OCR_DIR.parent, name, "vlm_reread", max(e for _, e in spans) - min(s for s, _ in spans))
        return vlm

    def arbitrate(self, base: list[dict], vlm: list[dict]) -> list[dict]:
        drop: set[int] = set()
        add: list[dict] = []
        n_new = n_swap = n_kept = 0
        for v in vlm:
            under = [i for i, p in enumerate(base) if inside(p["bbox"], v["bbox"]) >= 0.5 or iou(p["bbox"], v["bbox"]) >= 0.3]
            if not under:
                add.append({**v, "src": "vlm"})
                n_new += 1
            elif all(base[i].get("score", 1.0) < self.min_score for i in under):
                drop.update(under)
                add.append({**v, "src": "vlm", "was": " ".join(base[i]["text"] for i in under)})
                n_swap += 1
            else:
                n_kept += 1
        self.stats.update(vlm_lines=len(vlm), vlm_added=n_new, vlm_replaced=n_swap, vlm_dropped=n_kept)
        keep = [p for i, p in enumerate(base) if i not in drop]
        return sorted(keep + add, key=lambda l: (l["bbox"][1], l["bbox"][0]))

    def warm(self):
        self.fast.warm()

    def close(self):
        for e in (self.fast, self.slow):
            if e is not None and hasattr(e, "close"):
                e.close()


def ingest_parallel(pending: list, limit: int | None, workers: int, slow_factory=None) -> list[Path]:
    """Read the uncached pages of `pending` ([(name, img, out, cached)]) with `workers` pages at once. Each page runs its
    PP-OCR pass in a thread with its own engine; all their VLM tiles share one pool of `workers` processes. Returns the
    outputs in `pending` order. Progress is the sum of the pages' fractions, so it only grows."""
    page_count = sum(not cached for _, _, _, cached in pending)
    fractions = [0.0] * len(pending)
    lock = threading.Lock()

    def reporter(i: int):
        def report(fraction: float):
            with lock:
                fractions[i] = fraction
                progress.report("ocr", round(1000 * sum(fractions)), 1000 * page_count, None)
        return report

    def read_one(i: int, name: str, img: Path) -> Path:
        engine = Cascade(pool=pool)   # the same engine as REGISTRY["hybrid"]
        try:
            return ingest_image(name, img, engine, config.OCR_DIR, limit, report=reporter(i))
        finally:
            engine.close()

    pool = VlmPool(slow_factory or partial(make, "hunyuan"), workers)
    pages = ThreadPoolExecutor(workers)
    try:
        futures = [None if cached else pages.submit(read_one, i, name, img) for i, (name, img, _, cached) in enumerate(pending)]
        return [out if f is None else f.result() for (_, _, out, _), f in zip(pending, futures)]
    finally:
        # Pool first: its queued tiles are cancelled, so a failed page does not leave the other pages' tiles to run.
        pool.close()
        pages.shutdown(wait=True, cancel_futures=True)
