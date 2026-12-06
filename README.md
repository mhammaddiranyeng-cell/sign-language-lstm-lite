# sign-language-lstm-lite

[![CI](https://github.com/mhammaddiranyeng-cell/sign-language-lstm-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/mhammaddiranyeng-cell/sign-language-lstm-lite/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-ee4c2c)
![Edge](https://img.shields.io/badge/edge-TorchScript%20%7C%20int8%20%7C%20ONNX%20%7C%20TFLite-green)

A small, end-to-end **sign / gesture recognition pipeline** built on **MediaPipe hand
landmarks + an LSTM**, sized for a Raspberry Pi. It goes from raw landmark sequences to
a debounced real-time recogniser and edge exports — and it runs fully offline with
**no webcam, no dataset download and no GPU**, thanks to a built-in synthetic landmark
generator.

## The problem

Camera-based sign recognition usually breaks down in three places:

1. **Data** — real sign datasets are large, licence-restricted, or need a camera rig just
   to start experimenting.
2. **Invariance** — raw MediaPipe coordinates change with where the hand is in the frame and
   how far it is from the camera, so a model overfits to the recording setup.
3. **Deployment** — a notebook model that classifies a pre-cut clip is not a live system:
   you need sliding windows, missing-frame handling, debouncing, and an export a Pi can run.

This repo solves each piece with small, tested, readable code.

## How it works

```
 webcam ──► MediaPipe Hands ──┐                    (21 landmarks × xyz per frame)
                              ├──► raw sequence (frames, 21, 3)
 synthetic generator ─────────┘
                │
                ▼  preprocess.py
   1. fill lost frames (linear interpolation; MediaPipe returns nothing → zeros)
   2. hand shape   : wrist-relative, ÷ palm size        → 63 features  (position/scale invariant)
   3. wrist motion : path vs. first frame, in palm units → 3 features  (keeps circles, pushes)
   4. resample to fixed 32 steps                        → (32, 66) static shape for TFLite
                │
                ▼  model.py
   LayerNorm → Linear(66→48)+ReLU → LSTM(64, unidirectional) → last state → Linear(→ classes)
                │
                ▼  infer.py
   StreamingRecognizer: 36-frame sliding window, stride 4, split at no-hand gaps,
   conf ≥ 0.75 and 2 agreeing windows before a gesture is emitted, no repeats
                │
                ▼  export.py
   TorchScript · dynamic int8 · ONNX* · TFLite* (AI Edge Torch)  + CPU latency benchmark
                                                     * when the optional toolchain is installed
```

**Why step 3 matters:** pure wrist-relative normalisation (what most tutorials do) erases
*where the hand moves*. A circling "please" and a static "stop" share the same hand shape, so
the trajectory channel is what separates them. `tests/test_preprocess.py` pins down both
properties: features are identical under translation/scaling, but the trajectory still
records a slide of exactly one palm width as `1.0`.

### Synthetic data

`synthetic.py` contains a parametric 21-point hand (finger-curl model in MediaPipe's
landmark order) and six motion primitives inspired by common signs:

| class | hand shape | motion |
|---|---|---|
| `hello` | open palm | waving (roll oscillation) |
| `yes` | fist | nodding |
| `no` | index + middle | snapping shut against the thumb |
| `thanks` | flat hand | forward + down from the chin |
| `please` | open palm | circling on the chest |
| `stop` | open palm | held still |

Every sample randomises position, size, 3-D rotation, amplitude, speed, phase, finger
curl, sensor noise, **left/right hand (mirroring)** and **dropped frames**. These are
motion primitives, not a linguistic dataset — record real ones with `signlstm capture record`
(same file format) and train with `--data`.

## Results (synthetic, CPU)

Default `train` run (150 sequences/class, 20 % validation, early stopping) on an Intel
laptop CPU, PyTorch 2.2:

| metric | value |
|---|---|
| held-out synthetic test accuracy (240 unseen sequences) | **100 %** (macro-F1 1.00) |
| streaming: gestures recognised in order (30 random 6-sign streams) | **180 / 180**, 1 spurious event |
| parameters | 32,922 |
| TorchScript fp32 / dynamic-int8 file | 145 KB / 64 KB |
| latency per window, batch 1, **1 thread** — fp32 | 0.87 ms mean, 1.18 ms p95 (~1,150 windows/s) |
| latency per window — dynamic int8 | 4.9 ms mean |
| training time | ~13 s |

Two honest notes:

- **Synthetic data is easy by design.** 100 % here proves the pipeline is wired correctly
  (invariances, gap filling, streaming), not that it reads real signers. Expect lower numbers
  on real captures; the same commands train on them via `--data`.
- **int8 is smaller but not faster on x86 for a model this tiny** — dynamic quantisation's
  per-call overhead dominates a 33k-parameter LSTM. Measure on your target (ARM/XNNPACK
  behaves differently) with `signlstm export`, which writes both numbers to `model_card.json`.

What made the streaming numbers good (both are in the code and tests):

1. **Gap-aware windows** — runs of ≥ 4 no-hand frames split the stream, so a window never
   blends the end of one sign with the start of the next through an interpolated gap.
   Spurious events over 90 gestures dropped from 19 to 3.
2. **Temporal-crop augmentation** — training also sees random 50–90 % crops of every
   sequence, because a live recogniser must name a sign while it is still being performed.
   Recall went from 161/180 to 180/180.

## Quick start

```bash
git clone https://github.com/mhammaddiranyeng-cell/sign-language-lstm-lite
cd sign-language-lstm-lite
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU-only PyTorch + NumPy

python -m signlstm train --out artifacts/model.pt     # ~1 min on a laptop CPU
python -m signlstm evaluate artifacts/model.pt        # precision / recall / confusion matrix
python -m signlstm predict artifacts/model.pt --gesture please
python -m signlstm stream-demo artifacts/model.pt     # live recogniser on a simulated stream
python -m signlstm export artifacts/model.pt --out-dir artifacts   # edge exports + benchmark
pytest -q
```

Example `stream-demo` output:

```
simulated stream: 324 frames @30fps = 10.8s
performed: stop -> no -> hello -> please -> yes -> thanks
  t= 1.07s  frame   32      stop  (96%)
  t= 2.80s  frame   84        no  (95%)
  t= 4.53s  frame  136     hello  (97%)
  t= 6.27s  frame  188    please  (97%)
  t= 8.00s  frame  240       yes  (95%)
  t=10.00s  frame  300    thanks  (94%)
recognised 6/6 gestures in order, 6 events emitted
```

### With a real webcam (optional)

```bash
pip install mediapipe opencv-python
python -m signlstm capture record --label hello --samples 30 --out data/mine.npz   # repeat per sign
python -m signlstm train --data data/mine.npz --out artifacts/mine.pt
python -m signlstm capture live --model artifacts/mine.pt
```

### TFLite / ONNX (optional)

```bash
pip install onnx onnxscript      # ONNX export
pip install ai-edge-torch        # PyTorch → TFLite (Linux x86_64 / macOS arm64)
python -m signlstm export artifacts/model.pt
```

Missing exporters are reported as `skipped: …` in `model_card.json` instead of crashing,
so the same command works on a minimal Pi install.

## Project layout

```
signlstm/
  landmarks.py   MediaPipe Hands layout + parametric hand-pose model
  synthetic.py   six randomised gesture generators
  preprocess.py  gap filling, invariant shape features, wrist trajectory, resampling
  model.py       SignLSTM (unidirectional, ~33k params)
  train.py       training (AdamW, label smoothing, crop augmentation, early stopping), metrics
  infer.py       Predictor + debounced StreamingRecognizer
  export.py      TorchScript / int8 / ONNX / TFLite + latency benchmark
  dataio.py      pickle-free .npz format for variable-length sequences
  capture.py     optional MediaPipe webcam recorder / live mode
  cli.py         `python -m signlstm ...`
tests/           35 pytest tests: invariances, gap filling, training accuracy, streaming, export
```

## Tech

Python 3.12 · PyTorch (LSTM) · NumPy · MediaPipe Hands (optional) · OpenCV (optional) ·
TorchScript · dynamic int8 quantisation · ONNX · TFLite via AI Edge Torch · pytest ·
GitHub Actions

## Related work

- **RiverExtract** — YOLOv8 waste sorting on a Raspberry Pi 4 driving a Delta PLC
- **edge-yolo-benchmark** — latency / FPS / memory benchmarking for edge detectors

## License

MIT
