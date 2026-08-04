# Cyclists Computer Vision

A computer vision pipeline built for a data-journalism story about cyclist
behavior on New York City streets. It takes an hour of footage from a camera
pointed at a busy intersection and produces a row per rider: which way they were
going, what they were riding, and whether they were touching a phone.

<!-- TODO: point this at the real Pages URL once the repo is created.
     It will be https://<user>.github.io/<repo-name>/ -->
**📊 [Read the story →](https://ericmrothman.github.io/cyclists-computer-vision/)**

## What it found

490 classified riders, from one hour of footage:

| Bike type | Riders | Share | Wrong way | Phone in hand |
|---|---:|---:|---:|---:|
| Electric Citi Bike | 263 | 53.7% | 11.8% | 9.5% |
| Other e-bike | 128 | 26.1% | 12.5% | 3.9% |
| Regular Citi Bike | 56 | 11.4% | 7.1% | 5.4% |
| Other road bike | 39 | 8.0% | 7.7% | 2.6% |
| Scooter | 4 | 0.8% | 0% | 0% |

Roughly one rider in fourteen was touching a phone.

Every crossing is a row in [`data/output/events.csv`](data/output/events.csv);
[`r/cyclists-computer-vision_001.R`](r/cyclists-computer-vision_001.R)
aggregates it into the `docs/data/*.csv` files the charts read. Rows with a
blank or `unsure` bike type are dropped, which is why 595 rows reduce to 490.

## How it works

```
video ─→ detect + track ─→ tripline crossing ─→ crop + clip ─→ classify ─→ events.csv
                                                                   │
                                              human review tool ───┘
```

1. **Detect and track.** YOLO finds bikes/riders frame by frame; ByteTrack
   assigns each one a stable track ID. Overlapping `bicycle`/`motorcycle`
   detections get merged so one rider doesn't become two tracks.
2. **Tripline crossing.** A camera profile (`data/camera_profiles/default.json`)
   defines one or more triplines. When a track crosses one, the direction of
   travel is recorded as `correct` or `wrong`.
3. **Evidence.** Each crossing saves a full-res crop, a thumbnail, and a ~1s
   video clip centered on the crossing.
4. **Classify.** Two fine-tuned classifiers run over that evidence — one for
   bike type, one for phone use.
5. **Review.** A browser tool plays each clip so a human can confirm or correct
   the model's call. Corrections feed the next round of training.

Every crossing ends up as a row in `data/output/events.csv`. The schema is
documented in [docs/SPEC.md](docs/SPEC.md) §3.

The classifiers were bootstrapped by hand-labeling crossings in the review tool,
then retrained on their own corrected output.

## Setup

Requires Python 3.10+ and `ffmpeg` on your PATH.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

YOLO base weights are not in this repo — Ultralytics downloads them on first
run, or drop your own `.pt` files in `models/`.

## Running it

Everything runs from the `python/` directory.

```bash
cd python
python run_vision.py --input ../data/input/video/my_video.mp4
```

Useful flags (`--help` lists all of them):

| Flag | What it does |
|---|---|
| `--profile PATH` | Camera profile defining the triplines |
| `--device mps\|cuda\|cpu` | Force an inference device (auto-detects by default) |
| `--imgsz N` | Detection resolution, longest side in px |
| `--start-frame N` | Resume a crashed run |
| `--no-phone-classify` | Skip the phone classifier, leave the field for a human |
| `--no-bike-type-classify` | Same, for bike type |
| `--debug-detections` | Log every raw detection to CSV for diagnosis |

### The browser tools

Three small Flask apps, each `python tools/<name>/app.py`:

- **`run_launcher`** (port 5055) — builds its form by introspecting
  `run_vision.py`'s argument parser, so it can never drift out of sync with the
  flags above. Queues runs and shows a live preview frame.
- **`review_tool`** — plays each crossing's clip for confirm/correct labeling.
- **`profile_editor`** — draw triplines on a frame to author a camera profile.

### Training

```bash
python training/build_bike_type_dataset.py   # reviewed rows → image folders
python training/train_bike_type.py
python training/sweep_phone_threshold.py     # pick an operating point
python training/promote_model.py             # promote to data/models/
```

## Layout

```
python/vision/      pipeline internals — detection, tracking, geometry, events
python/tools/       Flask tools (run launcher, review, profile editor)
python/training/    dataset building, training, threshold sweeps, promotion
python/tests/       pytest suite
docs/               the published site (GitHub Pages) + SPEC.md
data/               camera profiles and result CSVs
r/                  R script for the summary stats
```

## Tests

```bash
cd python && python -m pytest
```

## What isn't here

The repo tracks code and the small result files that back the story. The working
set — ~48GB of source footage, per-rider crops and clips, training images,
trained weights, and the Premiere/After Effects projects — stays local. See
`.gitignore`.

Enough is here to read the code and check the numbers, not to re-run the
pipeline on the original footage.

## Notes

Built with heavy assistance from LLMs; [docs/SPEC.md](docs/SPEC.md) is the
living design document that drove the work and is by far the most detailed
description of how any of this is meant to behave.

## License

MIT — see [LICENSE](LICENSE). This covers the code. The story text, footage, and
imagery are © 2026 Eric Rothman, all rights reserved.
