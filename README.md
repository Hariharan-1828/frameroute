<div align="center">

# frameroute

**Stop paying your vision model to look at the same frame twice.**

Budget-constrained frame selection for video AI pipelines: a cheap CPU change detector decides which frames are worth an expensive model call.

[![Tests](https://github.com/Hariharan-1828/frameroute/actions/workflows/tests.yml/badge.svg)](https://github.com/Hariharan-1828/frameroute/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/frameroute?color=5b8cff)](https://pypi.org/project/frameroute/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](https://github.com/Hariharan-1828/frameroute/blob/main/pyproject.toml)
[![Core deps: numpy + opencv](https://img.shields.io/badge/core%20deps-numpy%20%2B%20opencv-5b8cff)](https://github.com/Hariharan-1828/frameroute/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/Hariharan-1828/frameroute/blob/main/LICENSE)

[**Website**](https://hariharan-1828.github.io/frameroute/) · [**Evidence**](https://hariharan-1828.github.io/frameroute/evidence.html) · [**Quickstart**](#quickstart) · [**Results**](#measured-results)

![frameroute on a synthetic lecture: 9 model calls for 520 frames, catching every slide change and a 0.5-second pop-up that uniform sampling misses](https://raw.githubusercontent.com/Hariharan-1828/frameroute/main/assets/demo.gif)

<sub>A real run on a generated slide clip (<code>examples/make_readme_gif.py</code>): 520 frames, 9 calls, every slide change and a 0.5&nbsp;s pop-up caught. Uniform sampling with the same budget (grey ticks) misses the pop-up.</sub>

</div>

---

## Why

Sending video to a vision-language model or a CLIP encoder is billed per frame.

- One hour at 1 fps is **3,600 model calls**. At $0.005 a call, that is $18 per hour of video.
- In lectures, meetings, CCTV and dashcam footage, most consecutive frames are nearly identical.
- Uniform sampling spends the same on a frozen slide as on the moment something happens, and it can step right over a short event.

frameroute sits in front of your model and spends calls where the video actually changes.

```
video / RTSP ─► change signals on a 160×90 frame ─► budget router ─► changed frames only ─► your VLM / CLIP
                (~2 ms per frame, CPU, no GPU)      (you set calls)
```

## How it works

| Stage | What it does |
| --- | --- |
| **Signals** (`signals.py`) | Histogram, edge and structural deltas on a 160×90 downscale, with ego-motion compensation and a per-tile residual so small objects are not averaged away. Fused into one novelty score per frame. |
| **Router** (`router.py`) | Cuts the cumulative-novelty curve into equal-area segments, so calls go where change accumulates rather than where the clock ticks. |
| **Hard triggers** | Any frame above a novelty threshold is kept, so a 0.4 s event is never averaged out. |
| **Max-gap** | No stretch of video goes unsampled for longer than you allow. |
| **Streaming** | `StreamingRouter` is a token-bucket version for live cameras: a calls-per-hour budget, decided frame by frame. |
| **Cascade** (`cascade.py`) | Two tiers: a cheap model for small changes, the expensive one only for large events. |

Your model, prompts and API keys are untouched. frameroute only decides *which* frames to send.

## Quickstart

```bash
pip install frameroute

# optional extras
pip install "frameroute[search]"   # CLIP, FAISS, OCR, Whisper
pip install "frameroute[bench]"    # evaluation harness
```

### Offline: pick frames from a file

```python
from frameroute import FrameRouter, analyze_video

track = analyze_video("lecture.mp4", weights="static_cam")          # cheap CPU signals
selection = FrameRouter(min_gap_sec=1.0).select(track, budget=50, policy="hybrid")

print(f"{selection.n_calls} calls for {track.n_frames_total} frames")
for pick in selection.picks:
    answer = your_vlm(frame_at(pick.idx))                              # your model, unchanged
```

Policies: `coverage` (equal-area novelty), `peak` (top novelty peaks with a minimum gap), `hybrid` (hard triggers and peaks first, coverage for the rest).

### Live: decide frame by frame

```python
import cv2
from frameroute import StreamingRouter

router = StreamingRouter(budget_per_hour=240, fps=30.0, max_gap_sec=30.0)
cap = cv2.VideoCapture("rtsp://camera")
idx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if router.should_spend(frame, idx):
        run_model(frame)
    idx += 1
```

### CLI

```bash
frameroute route   lecture.mp4 --budget 50 --policy hybrid --min-gap 1   # select frames
frameroute cost    lecture.mp4 --usd-per-call 0.005                     # price policies, no model calls
frameroute audit   meeting.mp4                                          # one-page Frame Budget Audit
frameroute signals lecture.mp4                                          # raw change signals
frameroute cascade video.mp4                                            # two-tier routing
python -m bench.selftest                                                # zero-GPU self-test
```

### MCP server (Claude Desktop, Cursor, agents)

```json
{ "mcpServers": { "frameroute": { "command": "frameroute-mcp" } } }
```

Tools: `route_video`, `cost_video`, `signals_video`, `audit_video`.

## Measured results

**Compression.** On a 23-minute lecture, 40,984 frames were reduced to 46 keyframes with every slide transition kept.

**Retrieval at a fixed budget.** Scored against on-screen slide text that neither index produced, 20 grounded queries per lecture (hit@5):

| Lecture | Calls | Every frame | Uniform (same calls) | frameroute |
| :--- | :---: | :---: | :---: | :---: |
| Cities & decarbonization | 104 | 0.450 | 0.600 | **0.750** |
| Deep learning | 131 | 0.450 | **0.750** | 0.650 |

Reproduce: `python -m bench.grounded_eval --video <file> --budget 80 --n-queries 20`. Raw outputs are in [`results/`](https://github.com/Hariharan-1828/frameroute/tree/main/results).

**What this shows.** Compared with sending every frame, retrieval held or improved while making **67–74% fewer calls**.

**What it does not show.** Against uniform sampling at the same budget, frameroute won one lecture and lost the other. The saving comes from sending fewer frames, not from beating uniform sampling at equal cost.

### Limitations

- Two lectures, 20 queries each: a sanity check, not a published benchmark.
- Slide and lecture footage only. Continuous-motion video (traffic, crowds, sport) is where change-aware routing helps least.
- CPU timings come from one Windows workstation, not a controlled rig.
- When nearly all the change sits in a few sharp spikes, the default `coverage` policy can re-select frames already taken by hard triggers and spend fewer calls than the budget allows. `hybrid` handles that case, as in the demo above.

## Multimodal search (`adve`, optional)

The `[search]` extra adds a video search stack built on the router:

| Modality | Module | Engine |
| --- | --- | --- |
| Visual | `adve.search` | CLIP ViT-B/32 + FAISS |
| On-screen text | `adve.vision` | EasyOCR + full-text index |
| Speech | `adve.audio` | Whisper |
| Fusion | `adve.vision.unified_search` | Time-aligned cross-modal retrieval |

## Project layout

```
frameroute/     core router: numpy + opencv only
  signals.py      CPU change detection, ego-motion compensation
  router.py       budget router + StreamingRouter
  cascade.py      two-tier routing
  policies.py     baselines (uniform, scene-cut)
  semantics.py    query-aware scoring
  adapters.py     pipeline adapters
  mcp_server.py   MCP stdio server
  cli.py          command line
adve/           optional multimodal search stack
bench/          evaluation harness: grounded eval, cost parity, audit, self-test
tests/          pytest suites
examples/       demo app and the script that renders the GIF above
results/        benchmark outputs cited in this README
website/        project site, deployed to GitHub Pages
```

## Development

```bash
git clone https://github.com/Hariharan-1828/frameroute.git
cd frameroute
pip install -e . pytest
python -m bench.selftest
pytest -q tests/test_audit.py tests/test_bench_modules.py tests/test_mcp_server.py tests/test_semantics.py
```

The search suites (`test_adve_v2.py`, `test_lean_indexer.py`, `test_two_stage_boost.py`) need `pip install -e ".[search]"`.

## Authors

**Asmitha** and **Hariharan** · maintained at [Hariharan-1828/frameroute](https://github.com/Hariharan-1828/frameroute)

## License

[MIT](https://github.com/Hariharan-1828/frameroute/blob/main/LICENSE)
