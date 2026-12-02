# docsearch - ask questions about scanned drawings, locally

Give it a scanned PDF/image (drawings with Traditional Chinese + numbers, no text layer) and a question or a keyword.
It OCRs the sheet, indexes the text *with its position and neighbourhood*, answers with a local LLM that must quote the sheet, and
saves annotated crops showing **where on the sheet** the answer came from. Nothing leaves the machine. Shipped as one Docker image.

```
PDF / image ──► page image ──► OCR (PP-OCRv6 + HunyuanOCR) ──► layout-aware chunks ──► hybrid retrieval ──► Qwen3-4B-Thinking
 (scan, A3)     300 dpi          tiles + merge                  heading path,           BM25 + BGE-M3 +        grounded answer
                                                                neighbourhood           reranker               + boxed crops
```

Why this OCR engine: [MODEL_SELECTION.md](MODEL_SELECTION.md) (task analysis, 4 engine families + a cascade measured on hand-read ground truth).

## Run with Docker

Needs: Linux, NVIDIA GPU with >= 12 GB (developed on an RTX 3060), NVIDIA driver >= 560 + [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), Docker Compose v2, ~35 GB free disk (11.5 GB image + 16.6 GB weights + working files).

```bash
docker compose build                        # image: 11.5 GB on disk (4.0 GB as a gzipped `docker save`): python, torch+CUDA, poppler, the code; no model weights inside
./docsearch.sh prefetch                     # once: ~16.6 GB of weights (bge-m3, bge-reranker, Qwen3-4B-Thinking, HunyuanOCR, PP-OCR) into the models volume

./docsearch.sh ask -f ~/drawings/sheet.pdf "消防泵浦幾HP?" "初沉池幾槽?體積各多少?"    # OCR (cached) + answer + evidence crops
./docsearch.sh keyword -f ~/drawings/sheet.pdf 初沉池                              # keyword hits with sheet position + boxed crops
./docsearch.sh chat -f ~/drawings/sheet.pdf                                        # interactive, models stay loaded ("/kw 連通管" = keyword)
```
`-f` takes a PDF, an image, or a folder (repeatable). OCR results are cached per page and engine. In the bake-off, the sys sheet took 187 s and the raft sheet 858 s; these are indicative shared-resource measurements, not upper bounds.



The final Docker run took 671 s after reusing 835 s of cached raft OCR; it OCRed sys in 122 s and rebuilt a 662-chunk index. This is not a cold two-file time. See [BENCHMARK.md](BENCHMARK.md) for the run and qualifications.

For a two-source benchmark, repeat `-f` for each PDF:

```bash
./docsearch.sh bench -f ~/drawings/raft.pdf -f ~/drawings/sys.pdf
```
A second positional PDF is parsed as the question fixture, not another source.

### Benchmark

Run the Traditional-Chinese question set with `python -m docsearch benchjson FILE`
(`--subset N --seed S` selects a deterministic, category-proportional subset;
questions whose answer status is not `有依據` and questions at `計算`,
`整合`, or `辨識` difficulty are always included). Optional `--ids Q001,Q002`,
`--out DIR`, and `--resume` select questions, output location, and skip recorded
ids. Results append to `results.jsonl`; `summary.md` reports pass/fail/review,
timings, and human comparison items. Pass means the reference numbers appeared
with evidence; fail means a required number was missing; review is unresolved,
including conflicting drawings. Machine grading is a coarse guard; a human must
check review items. Expect several minutes per question on GPU.
Results land in `$WORK_DIR` (default `./work`): `ocr/` (lines + boxes as JSON), `index/`, `answers/<question>/` and `hits/<keyword>/` (overview + zoomed crops with red boxes), `bench/report.md`.

Useful environment variables for `docsearch.sh` / `docker compose`:

| Variable | Meaning | Default |
|---|---|---|
| `WORK_DIR` | generated files | `./work` (next to where you run the script) |
| `DOCS_DIR` | folder of PDFs for `build` | the current folder |
| `MODELS_DIR` | model weights; point at an existing `~/.cache/huggingface` to skip the download | named volume `models` |
| `HF_HUB_OFFLINE=1` | disable Hugging Face fetches (not a firewall; RapidOCR can still download missing ONNX weights) | `0` |
| `DOCSEARCH_OCR_ENGINE` | `hybrid` (default: PP-OCRv6, then HunyuanOCR only where PP-OCR is unsure), `ppocrv6-m-u20` (PP-OCR only: ~6x faster on the raft sheet, weaker on tiny pipe labels, needs 4.3 GB less weights), `ppocrv5`, `hunyuan`, `paddlevl` | see `docsearch/engines.py` |
| `DOCSEARCH_VLM_BATCH` | tiles per HunyuanOCR call in the `hybrid` re-read. Values above 1 batch the tiles: 4 was 1.56x faster on the Mac M4, but only 2 of 8 tiles matched the one-at-a-time output, and one tile lost tank labels, so batching stays off | `1` |
| `DOCSEARCH_VLM_WORKERS` | `hybrid` only: pages whose PP-OCR pass runs at once, and worker processes that each hold one HunyuanOCR and serve the re-read tiles of all those pages. Each worker adds one HunyuanOCR in GPU memory (about 2-3 GB, an estimate, not measured here). Above 1 this takes precedence over `DOCSEARCH_VLM_BATCH`, which is then ignored | `1` |

### Testing and benchmarking history

Regenerate the offline page with `python -m docsearch.history --curated docs/history/history.json [--bench work/bench-json] --out work/history.html`. The curated JSON already carries the last measured numbers, so `--bench` (which reads each run's `results.jsonl` and `summary.md`) is optional. To add a run, append an entry to `runs` in `docs/history/history.json` with its `per_question` rows (id, category, difficulty, grade, seconds only; never question or answer text), list questions added after the run started in `appended_questions`, then run `python -m unittest tests.test_history`. Adding `--benchmark PRIVATE.json` (with `--bench`) embeds each question's text, reference answer and the engine's answers in the grid's detail views; that output contains private benchmark text, so never commit or publish it, and the generator refuses an `--out` under `docs/`.

The models and engines table has an All / LLM / OCR / Reranker / Embedding selector and sortable columns. Its timing column separates machines: LLM means are calculated from the recorded per-question run times, with run counts and stated concurrency; other timings are curated with their sources. When adding a model, set its required `kind` to `llm`, `ocr`, `reranker` or `embedding`. For curated non-LLM timings, optionally add a `timing` list of objects with `machine` (a machine id), `text` and `source`; leave it absent when not recorded. Done experiments need a dated `date` string.

### Answering LLM and context (benchmark switches)

| Variable | Meaning | Default |
|---|---|---|
| `DOCSEARCH_LLM_BACKEND` | `transformers` (in-process, Qwen loaded by `transformers`) or `http` (OpenAI-compatible `/chat/completions` server; `openai` is an alias) | `transformers` |
| `DOCSEARCH_WEB_WORKERS` | Concurrent web question subprocesses, 1–4; `http` backend (`openai` alias) only, otherwise forced to 1. Each subprocess uses the shared retrieval-model server (default) or loads its own retrieval models (about 3–5 GB on Mac, `DOCSEARCH_WEB_SHARED_MODELS=0`). Builds run exclusively. | `1` |
| `DOCSEARCH_WEB_SHARED_MODELS` | `1`: web question jobs share one model server for the embedder and reranker (see Shared retrieval models below); `0`: each question loads its own. | `1` |
| `DOCSEARCH_INDEX_CACHE` | `0` turns off the repeat-upload index cache (see Repeat uploads below); any other value leaves it on | `1` |
| `DOCSEARCH_LLM_URL` | base URL of the OpenAI-compatible server, used when the backend is `http` | `http://127.0.0.1:8081/v1` |
| `DOCSEARCH_LLM_API_KEY` | optional bearer token sent to that server | empty |
| `DOCSEARCH_LLM_MODEL` | model name sent in the request (and the id recorded in benchmark results) | `Qwen/Qwen3-4B-Thinking-2507` |
| `DOCSEARCH_LLM_THINK` | HTTP backend thinking mode: `default` uses the server default, `on` enables thinking, `off` disables it | `default` |
| `DOCSEARCH_TEMPERATURE` | HTTP think-off sampling temperature; `0` = greedy | `0.7` |
| `DOCSEARCH_PRESENCE_PENALTY` | HTTP think-off presence penalty; `0` omits it | `1.0` |
| `DOCSEARCH_RETRY_PRESENCE_PENALTY` | HTTP think-off presence penalty for the one retry after a repeating answer; retry also uses repetition penalty `1.1` | `1.5` |
| `DOCSEARCH_CONTEXT` | `chunks`: the top-`DOCSEARCH_TOP` reranked chunks; `sheet`: every block and section chunk of every sheet, the same text for each question | `chunks` |
| `DOCSEARCH_FACTS` | `0` turns off the matching parsed drawing rows and code-computed results that are added to the prompt; on by default after a paired test on 40 questions not used in development (MODELS.md section 5) | `1` |
| `DOCSEARCH_ABSENT_GUARD` | `0` turns off the absent-equipment check. When on, a question naming a pump, blower, fan, dosing machine, flow meter or mixer that no OCR line in the index carries is answered NOT FOUND, listing the nearest drawing items, without retrieval or the LLM. Location words in between and OCR-dropped characters still count as present (`docsearch/absent.py`) | `1` |
| `DOCSEARCH_DIRECT_ANSWER` | `0` turns off the direct sized-count answer. When on, a family count asking volume or size whose calc-sheet tanks and plan-measured tanks together equal the plan labels by name is answered from the rows (one line per tank, with row ids), without the LLM. It falls back to the LLM when the question names the calc sheet, design or plan measurement, when the counts disagree, or when only the count is asked (`docsearch/factquery.py`) | `1` |
| `DOCSEARCH_LANG_GUARD` | `0` turns off the language guard. When on, an answer to a question in Chinese that comes back mostly in English (fewer than 20% of its letters are CJK, at least 3 Latin words) gets one extra LLM call that translates it into Traditional Chinese; the translation is kept only if it is Chinese and its digit runs match the original (`Engine._lang_guard` in `docsearch/search.py`); the result then carries `lang_guard` | `1` |
| `DOCSEARCH_TOP` | number of reranked chunks in `chunks` mode | `12` |
| `DOCSEARCH_SEED` | sampling seed of the answering LLM. The `http` backend sends it only when this is set: unset, no seed is sent and mlx_lm.server batches concurrent web questions; set, answers repeat run to run but the server serves them one at a time. Vary it to measure run-to-run noise | unset (`0` on the transformers path) |
| `DOCSEARCH_THINK_TOKENS` | reasoning-token budget of the answering LLM before its thought is closed and the answer is written; the `http` backend asks for this plus `answer_tokens` (1500) | `7000` |
| `DOCSEARCH_REREAD` | crop re-read by a vision model (`docsearch/reread.py`): `0` off, `openai` (OpenAI-compatible server at `DOCSEARCH_REREAD_URL`), `hunyuan` | `0` |
| `DOCSEARCH_REREAD_URL` | base URL of the vision server, used when `DOCSEARCH_REREAD=openai` | `http://127.0.0.1:8082/v1` |
| `DOCSEARCH_REREAD_MODEL` | model name sent to the vision server | `mlx-community/Qwen3-VL-4B-Instruct-4bit` |
| `DOCSEARCH_REREAD_MAX` | crops re-read per question | `12` |
| `DOCSEARCH_GEOMETRY` | `0` turns off per-tank plan footprints measured from the page image (`docsearch/facts_geometry.py`); the rows appear only when the plan's caption formula, the member count, the tank heights and the printed total all agree with the measurement | `1` |
| `DOCSEARCH_TABLE_REREAD` | `0` turns off the OCR-time re-read of pump specification boxes (`docsearch/table_reread.py`: each box is cropped, scaled 3x and read again by the same OCR engine; the page-level title line is kept) | `1` |
| `DOCSEARCH_ANSWER_FORMAT` | `0` turns off deterministic answer formatting (`docsearch/answerfmt.py`) and returns the model's answer unchanged | `1` |

The `http` backend talks only to a server you run on your own machine (`DOCSEARCH_LLM_URL` defaults to `127.0.0.1`); no cloud service is called and no API key is needed.

Answer formatting is on by default. It standardizes voltage, frequency and cubic-metre unit spelling; adds a missing electrical phase only when an unambiguous matching evidence row supports it (for a bare voltage, the phase and frequency of that row); appends the decoded tank size (length, width, wall height and effective depth in cm) after each raw `L×W×H/D` size when the question asks for a size; and adds `小於`, `不大於`, `大於` or `不小於` to a single bare limit when the question asks for a 上限 or 下限 and the evidence states its comparator. Numeric values are not changed. The result includes the original model answer as `answer_raw`. Replayed over the stored Qwen3-4B-Thinking answers to 146 benchmark questions it changed 14 answers, turned 7 partial answers into correct ones and made none worse.

With `DOCSEARCH_LLM_BACKEND=http` the LLM is not loaded or downloaded here; the embedder and reranker still are. Examples:

```bash
# llama.cpp (NVIDIA box)
llama-server -m <model>.gguf --port 8081 -ngl 99 -c 16384
DOCSEARCH_LLM_BACKEND=http DOCSEARCH_LLM_URL=http://127.0.0.1:8081/v1 DOCSEARCH_LLM_MODEL=<model> python -m docsearch benchjson <questions.json> --subset 40 --seed 1

# MLX (Apple silicon)
python -m mlx_lm.server --model <repo> --port 8081
DOCSEARCH_LLM_BACKEND=http DOCSEARCH_LLM_URL=http://127.0.0.1:8081/v1 DOCSEARCH_LLM_MODEL=<repo> python -m docsearch benchjson <questions.json> --subset 40 --seed 1
```

On a Mac that also runs the OCR upload, bound MLX's buffer cache. Without a limit, a few concurrent long answers leave about 15 GB of freed Metal buffers wired in the LLM server, and the HunyuanOCR re-read of the next upload runs out of GPU memory. Start the server through this wrapper instead:

```bash
python -c 'import sys, runpy, mlx.core as mx; mx.set_cache_limit(2 << 30); sys.argv = ["mlx_lm.server"] + sys.argv[1:]; runpy.run_module("mlx_lm.server", run_name="__main__")' --model <repo> --port 8081
```

### Crop re-read (benchmark switch, default off)

Off unless `DOCSEARCH_REREAD` is set. It needs a vision server on port 8082 (the 8081 port is the answering LLM). Steps:

1. Start the reader, for example `mlx_vlm.server --model mlx-community/Qwen3-VL-4B-Instruct-4bit --port 8082`, or `llama-server` with the GGUF and mmproj on port 8082.
2. `DOCSEARCH_REREAD=openai python -m docsearch.rereadcheck precheck` writes crops, `report.json` and `report.md` to `work/reread-precheck/openai`. Check P1 and P3 in the report; P2 is a human check of the bore crops the report lists.
3. `DOCSEARCH_REREAD=openai python -m docsearch.rereadcheck fill <questions.json> --ids-file work/bench-json/retained-ids.csv` fills the crop cache. It runs no LLM and prints only ids, counts and seconds.
4. Stop the reader, then run `DOCSEARCH_REREAD=openai python -m docsearch benchjson <questions.json>` with the baseline arguments.

### Shipping it to someone else

- **Image:** `docker save docsearch:latest | gzip > docsearch-image.tgz` -> on the other machine `docker load < docsearch-image.tgz`; copy `docsearch.sh` and `docker-compose.yml` (or `docker compose build` from this folder).
- **Weights, online:** `./docsearch.sh prefetch` on the other machine.
- **Weights, offline:** on a connected machine run `prefetch`, then `tar czf models.tgz -C <MODELS_DIR> .` (about 16.6 GB); on the target extract into a folder and run with `MODELS_DIR=<that folder> HF_HUB_OFFLINE=1`.

### Local browser Q&A

The browser interface is same-origin and loopback-only; it uploads files to the
local service and does not send them to a hosted service. For Docker, start the
web service (the existing CLI service remains available separately):

```bash
docker compose up --build web
# Then open http://127.0.0.1:8000
```

The image does not contain model weights (it is `BAKE_MODELS=0` by default, to stay about 11.5 GB instead of about 28 GB). Weights download on first use into the `models` volume, about 16.6 GB in total: BGE-M3, the reranker and Qwen3-4B, plus HunyuanOCR the first time OCR runs. In testing, the first question took over 15 minutes for that reason, and the first real-drawing OCR waited on the HunyuanOCR download. Run `./docsearch.sh prefetch` once beforehand, or set `MODELS_DIR` to an existing populated Hugging Face cache, to avoid the wait.

Without Docker, install the dependencies and models as above, then run:

```bash
docsearch serve
# Then open http://127.0.0.1:8000
```

The browser accepts up to 10 PDF/image files per upload, 50 MiB per file and
100 MiB total. Supported extensions are PDF, PNG, JPG/JPEG, TIF/TIFF, BMP and
WebP. Extension checks are only preliminary; the service validates actual
files, and rejects PDFs over 20 pages and images over 100 megapixels. OCR and
indexing happen on the first upload, so processing can take minutes or longer
depending on page count, cache state and hardware. Subsequent questions are
independent, not a chat with earlier answers as context. Answers cite printed
text and may be wrong; inspect the displayed evidence crops, especially for
small labels and important numbers. The interface and its session are local;
uploaded material and generated results are retained in the configured work
area on disk, not automatically erased when the browser closes. The page history
and collection ownership exist only in the current browser session; restarting
the service loses that history and session access, but does not delete retained
files. Remove data from that work area when it is no longer needed.

Each cited evidence item is shown with its own crop, and a running or queued upload or question can be stopped with its Stop button or `POST /api/collections/{id}/cancel` and `POST /api/collections/{id}/questions/{question_id}/cancel` (same-origin, with the CSRF token).

### Progress and timing

Collection and question records include `run_seconds` (null while queued, then frozen), `queued_seconds`, and `progress` (`stage`, `percent`, `done`, `total`, `unit`). Collection stages are queued, prepare, ocr, index, ready and failed; question stages are queued, retrieve, reason, answer, ready and failed. Percentages are estimates: collection prepare spans 0–5%, OCR 5–65% by page fraction (including hybrid PP-OCR and conditional VLM work), and indexing 65–100% according to embedding chunks. Question retrieval spans 0–12%, reasoning 12–95% based on generated tokens relative to a typical 4,000-token answer, and answer preparation 95–99%; completion is 100%. Estimates do not limit processing.
Embedding batches use 64-chunk slices (model batches of 16); saved vectors retain the existing fp16 format and may differ from a single encode call only by fp16 padding noise.

### Shared retrieval models (web service)

The web service starts one model server (`python -m docsearch.modelserve`) when the first question runs. It loads BGE-M3 and the reranker once and answers every question subprocess over a local Unix socket (`<work>/web/models.sock`, with a random authkey per server start), so questions no longer reload about 3–5 GB from disk each time. It is restarted if it dies and stopped with the web service. It holds models only: each question still loads only its own collection's chunks and index, and collection (upload/index) jobs are unchanged. Set `DOCSEARCH_WEB_SHARED_MODELS=0` to keep per-question loading. The server is also skipped when the socket path is too long for the OS, and question jobs fall back to local loading when the socket is unreachable.

### Repeat uploads (index cache)

An upload whose file names, order and contents match an earlier upload reuses that upload's OCR and index instead of running them again. The key also covers the source of the OCR and indexing modules and the `DOCSEARCH_*` settings they read, so a code or settings change rebuilds. Cached entries live in `<work>/web/_cache` and are hardlinked into each collection, so they use disk space once. Nothing is evicted automatically; delete `<work>/web/_cache` to reclaim space. `DOCSEARCH_INDEX_CACHE=0` turns the cache off.

### Reaching it from other devices (opt-in)

The default is loopback-only: the service answers only on `127.0.0.1` and accepts only `localhost`, `127.0.0.1` and `::1` as Host. To serve a Tailscale address, bind to that address and allow its name explicitly:

```bash
DOCSEARCH_BIND=100.104.213.53 DOCSEARCH_ALLOWED_HOSTS=100.104.213.53 docker compose up -d web
# Then open http://100.104.213.53:8000 from a tailnet device
```

Without Docker: `DOCSEARCH_ALLOWED_HOSTS=100.104.213.53 docsearch serve --host 100.104.213.53`.

There is no login. Every device that can reach that address can upload files and use the GPU. The Host and Origin checks defend against browser-based attacks (DNS rebinding, cross-site requests); they do not defend against an untrusted network peer. Bind to the tailnet address only, never `0.0.0.0`. Traffic is plain HTTP; Tailscale (WireGuard) encrypts it in transit.



## Run without Docker

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126 && pip install -r requirements.txt && pip install --no-deps .
sudo apt install poppler-utils
docsearch prefetch
docsearch ask -f sheet.pdf "消防泵浦幾HP?"
```

## Run on a Mac (Apple Silicon)

The Mac runs docsearch natively, not in Docker: Docker Desktop on macOS cannot pass the GPU to containers, and the Docker image is NVIDIA-only (CUDA). Natively, PyTorch uses Apple's MPS backend.

Requirements: Apple Silicon, macOS 15, [Homebrew](https://brew.sh), [uv](https://docs.astral.sh/uv/), about 35 GB free disk (16.6 GB weights plus the environment), 24 GB of memory recommended.

```bash
deploy/macos/install.sh                                                  # once: .venv, torch (version from the Dockerfile), poppler, weights
DOCSEARCH_BIND=100.76.130.63 DOCSEARCH_PORT=8010 deploy/macos/run.sh     # foreground server
deploy/macos/launchagent.sh install --bind 100.76.130.63 --port 8010     # start at login, restart on crash
deploy/macos/launchagent.sh status                                       # also: restart, uninstall
```

`install.sh` is idempotent and takes `--no-weights` (skip the download) and `--allow-cpu` (continue when MPS is unavailable). It never uses sudo. The LaunchAgent logs to `~/Library/Logs/docsearch/`, and its plist is `~/Library/LaunchAgents/com.docsearch.web.plist`. It runs only while you are logged in.

Device selection is automatic (CUDA, then MPS, then CPU). Set `DOCSEARCH_DEVICE=cpu` or `DOCSEARCH_DEVICE=mps` to override it. On Apple Silicon the embedder and reranker run on the GPU (MPS) in float16; on CPU-only hosts they run in float32, because float16 matmul is very slow on CPU. `run.sh` takes the work folder from `DOCSEARCH_WORK` (default `~/ocr-docsearch/work`).

Limits:

- There is no login. Bind only to the tailnet address (`run.sh` and `launchagent.sh` refuse `0.0.0.0` and `::`). The default allowed Host is the bind address; traffic is plain HTTP inside Tailscale's encrypted tunnel.
- `install.sh` runs `brew install poppler` only when `pdftoppm` is missing, and brew may upgrade poppler's dependency formulae at that point.
- Measured once on a 24 GB Mac mini M4 (A3 sys sheet, hybrid OCR): OCR about 110 s, indexing 78 s, and one question 462 s from the command line, with a peak memory footprint of 15.2 GB. Through the LaunchAgent service, questions took roughly 10 to 15 minutes on a Mac that was also running other memory-heavy services (an MLX LLM server, embedding servers, Docker). For comparison, the same question (initial settling tanks) took 212 s in the container benchmark on an NVIDIA RTX 3060; the easiest benchmark question took 63 s there. One measurement per setting, not a benchmark.
- The Qwen3-4B answerer needs about 14 GB while it runs. On a 24 GB Mac that is already near full, expect heavy swapping; free memory before you ask, or use the NVIDIA machine for question answering.

## Commands

| Command | What it does |
|---|---|
| `docsearch ask [-f FILE] "question" ...` | OCR (cached) -> index -> retrieve -> answer; prints the answer, the search terms used, and writes boxed evidence crops |
| `docsearch keyword [-f FILE] TERM` | block-level keyword search (tolerates OCR noise, ignores Traditional/Simplified and case); prints sheet position and writes crops |
| `docsearch chat [-f FILE]` | interactive loop keeping the models loaded |
| `docsearch facts [-f FILE] [--tsv] [--ask Q ...] [--questions FILE --ids Q001,Q002]` | extract rows from the index without loading a model; inspect rows, question matches or question-set summaries |
| `docsearch build [PDF\|DIR ...]` | OCR + index everything (no question); `ingest` = OCR only, `index` = index only |
| `docsearch bench [questions.json]` | run the reference questions, write `work/bench/report.md` (human answer next to system answer) |
| `docsearch prefetch [--only ocr embed rerank llm]` | download weights |

Offline unit tests (no GPU, no weights): `python -m unittest discover -s tests` - calculator and tank-size decoding.

**Pipeline trace page.** `python -m docsearch.trace --question-file Q.json --result-file RESULT.json [--result-base-file BASE.json] [--pdf FILE_OR_DIR] --out work/trace.html` writes one self-contained HTML file that steps through a single question: page and OCR lines, chunks, query expansion, BM25 and dense hits, RRF, rerank, entity anchoring, fact rows, the exact prompts with and without fact rows, and the answers against the reference. It reruns only the retrieval stages (no LLM), so it needs the embedding and reranker weights; open the file in a browser, offline. The build records each indexing stage's wall-clock seconds in `<work>/timing.json`, and `--timing FILE` (default: that file when present) adds them to the answers stage timeline.

## How it answers

1. **OCR** (`ocr_ingest.py`, `engines.py`): the embedded scan is reused as-is (else a 300 dpi render); the page is cut into overlapping 1280 px tiles, read by PP-OCRv6-medium (RapidOCR / ONNX), and duplicate lines from tile overlaps are merged (containment-aware). Tiles where at least two lines have a PP-OCR confidence below 0.75 (garbled tiny labels) are re-read by HunyuanOCR (`cascade.py`); its lines are added where PP-OCR found nothing or replace only the unsure PP-OCR lines. Every line keeps its box.
2. **Index** (`index.py`): lines are grouped into text blocks (size-capped union-find on box distance), headings give each block a section path, every block also gets a *neighbourhood chunk* (the block plus nearby blocks, in reading order) - a label on a plan only means something next to the tank it sits in - and every level-2 heading (`三、處理單元功能計算 > 1. 初沉池`) gets a *section chunk* holding everything under it, so one unit's design values are read together and apart from the next unit. Text is folded Traditional -> Simplified for matching (OpenCC + CAD variants such as 沈/沉, 汙/污), so `沈澱池` finds `沉淀池`.
3. **Retrieval** (`search.py`): the question is expanded with synonym groups from `glossary.json` (泵浦 / 水泵 / 幫浦; 連通管 / 聯通管 / 連接管; ...), then BM25 over character n-grams and BGE-M3 dense vectors are fused with RRF, re-ranked by BGE-reranker-v2-m3, and near-duplicate chunks are dropped so one region cannot fill the context.
   Unless `DOCSEARCH_FACTS=0`, structured rows extracted from OCR lines are selected for the question; matching rows and code-computed counts, sums and conflicts appear before the question. With no match, the original prompt is unchanged.
   Fact rows from plan geometry (`plan_dims`) give each tank's measured width, length and volume where a plan prints one caption formula for several tanks (`7.9x3.52x1.85x2+4.675x7.9x1.85x2`) without saying which tank has which footprint: the measured pixel widths are ranked and matched to the formula's widths, and nothing is emitted when any consistency check fails. A pump bore read without an inch mark is kept as an unreliable row with no value, since a lost `3"` has been misread as a bare digit. A question that names a plan (`污水處理槽(1)平面圖`) counts only the tanks that plan lists, and `第N組` selects the calc-sheet group `(N)`.
4. **Answer:** Qwen3-4B-Thinking-2507 gets the top chunks and the sheet outline and must separate "stated" from "inferred". It never does arithmetic itself: it writes `{{7.9*3.525*3.2}}` and `calc.py` (a restricted evaluator, no `eval`) replaces it with `7.9*3.525*3.2 = 89.11`. It uses matching fact rows as evidence even when their chunk ids are not shown, and reports a value under different printed wording with a short note. NOT FOUND is for an unnamed item or an unprinted kind of value, not a reason to substitute a different item.
5. **Show:** `answers/<question>/` holds an overview of each sheet with numbered red boxes round the cited lines, plus a zoomed crop per cited chunk.

### Unit-specific retrieval

For questions naming a unit ID, retrieval retains up to three matching chunks
from the reranked candidate pool, replacing lower-ranked nonmatches. Matching
normalizes common ID punctuation and does not add evidence outside that pool.
Family-only questions keep the usual retrieval order.

## Limits (read before trusting an answer)

- OCR of the tiny coloured pipe labels on the raft sheet is the weak spot (MODEL_SELECTION.md sections 4.3-4.4): the cascade reads their sizes and counts but still garbles the words (`連通管` -> `通氧管`), and HunyuanOCR sometimes writes Simplified script. Always check the evidence crops for numbers that matter.
- Answers come from printed text only: the system does not count drawn symbols and does not read dimensions off the geometry.
- The LLM is sampled; HTTP think-off uses temperature 0.7 by default (set `DOCSEARCH_TEMPERATURE` to change it), while thinking uses 0.6. Wording can differ between runs. A question takes minutes on an RTX 3060 (the Thinking model reasons before it answers).
- The benchmark is a small development demonstration, not statistical accuracy evidence. Human-reference wording means assistant-read visual references, not independent engineer validation; see [BENCHMARK.md](BENCHMARK.md).
- `HF_HUB_OFFLINE=1` disables Hugging Face fetches only; prefetch all weights. It does not block the network or RapidOCR missing-ONNX downloads. Use Docker network controls for actual isolation. The baked-weight image variant and cross-machine restore were not tested.
