# ANPR Uzbekistan — License Plate Recognition

*Читать по-русски: [README.ru.md](README.ru.md).*

A service that reads Uzbek car plates from photos and live video. **YOLO11** finds the
plate, a custom **TPS-ResNet-BiLSTM-CTC** model reads the text, domain rules for Uzbek
plate formats pick the valid candidate, a tracker votes across frames, and results go out
over REST and WebSocket (FastAPI).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IzzatulloOne/plate-recognition-uz/blob/main/notebooks/demo.ipynb)
— try it on your own photo, nothing to install.

## Accuracy — measured, not estimated

Every number below comes from a benchmark run and is reproducible with one command.
Ground truth is taken automatically from the source site's labels, so there is no hand
annotation to trust.

| Set | Result |
|---|---|
| 80-photo historical eval | **80 / 80** |
| Held-out set, 3,568 photos the model never saw | **93.7%** — private plates 96%, trailers 80%, motorcycles 12% |

**v1 → v3 on the same 80-photo set, same command:** 80/80 vs 71/80, **zero regressions.**
4 of the 9 fixes are two-line trailer plates the first version could not read at all; the
rest are character-level fixes (0/O, 1/4, 5/6). Both checkpoints are public on Hugging
Face, so anyone can re-run the A/B and check.

> The evaluation photos are scraped from a third-party site and cannot be redistributed,
> so the public demo runs on a photo you upload. The aggregate numbers are reproducible
> locally with the private set.

## Architecture

```
frame → YOLO11 (detector) → crop → TPS-ResNet-BiLSTM-CTC → UZ format rules → tracking + voting → event
```

- **Photo (REST):** detect, then recognize everything found — one frame, one shot.
- **Video (tracked session):** tracking runs *before* recognition. On video ~90% of
  recognizer calls are re-reads of an already-identified plate, so the session reads a
  track until it has enough votes, then re-reads only if the plate grows or enough frames
  pass. Measure the speed-up on your own clip with `tools/speed_ab.py` (it toggles
  `ANPR_SKIP_CONFIRMED` and prints frames/s for both modes).
- **Refuses to guess:** on tiny crops the model returned a wrong plate at 0.96 confidence
  with a valid format, so a plate-size threshold was added — silence beats a convincing
  wrong answer.

## Quick start

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# both trained models from Hugging Face (public, no token)
python -c "from huggingface_hub import hf_hub_download as d; \
d('IzzatulloOne/anpr-uz','best_accuracy.pth',local_dir='.'); \
d('IzzatulloOne/anpr-uz','anpr-det-v1.pt',local_dir='models')"

uvicorn app.main:app --port 8000
```

- Demo page (camera → WebSocket → live boxes): <http://localhost:8000/>
- One photo: `curl -X POST http://localhost:8000/v1/recognize -F "file=@car.jpg"`
- Video/camera from the terminal: `python -m tools.ws_client --video clip.mp4 --fps 8`

## What's inside

- Trained the recognizer from scratch — dataset collected and cleaned by hand, all
  training and evaluation run by me.
- Two CTC heads, 95 classes; two-line trailer plates are read by "unfolding" the lower
  line next to the upper one, so a single pass reads them.
- The tracker combines IoU with text matching, so one plate on a moving camera does not
  split into many tracks and fire duplicate events; this is locked by a regression test on
  hand-labelled video.
- Weights are not in git (196 MB + 5 MB) — they live on Hugging Face:
  [IzzatulloOne/anpr-uz](https://huggingface.co/IzzatulloOne/anpr-uz).
- Deeper design notes and every measurement: [CLAUDE.md](CLAUDE.md) and
  [models/registry.json](models/registry.json).

## Stack

Python, FastAPI, PyTorch, OpenCV, YOLO11 / Ultralytics, SQLite, WebSocket, Docker, pytest.
