# ⚽ AI Personal Footballer Assistant

Pose-based shooting coach for football players. A ViTPose-B model fine-tuned on football shots tracks the player
through a shot. The assistant then measures shooting biomechanics, benchmarks them against **200 professional
shots**, finds the most similar pro shot ("pro twin") and gives coaching tips, all inside a Gradio web app.

## Results (400 held-out 3DSP frames, 12 limb joints)

| model | mean L2 (px) | median L2 (px) | PCK@10px |
|---|---|---|---|
| COCO ViTPose-B (baseline) | 6.59 | 3.41 | 81.7% |
| Fine-tuned | 3.59 | 2.05 | 93.1% |
| **Fine-tuned + flip TTA** | **3.43** | **1.98** | **93.8%** |

−48% error vs baseline (paired t-test p < 1e-30; better on 87% of frames).
The validation set was also used to pick the checkpoint (epoch 3), so these are validation scores.

## Repository layout

```
app.py                       Gradio demo (example shots / upload frames / upload video)
footballer/
  config.py                  paths, keypoint schema, constants
  pose.py                    SoccerPose: fine-tuned ViTPose wrapper (batched, TTA, confidence)
  biomech.py                 kicking foot, strike frame, 7 shooting metrics, smoothing
  coach.py                   coaching rules and text
  assistant.py               FootballerAssistant: full pipeline + JSON / table outputs
  report.py                  one-page report card figure
  video.py                   video -> 25 fps player crops (optional YOLO detection)
  data.py, dataset.py        3DSP / CrowdPose loading, train/val split, training Dataset
scripts/
  download_data.py           get 3DSP (+ CrowdPose for training)
  train.py                   fine-tune ViTPose-B
  evaluate.py                baseline vs fine-tuned (tables, significance tests, figures)
  build_assistant_data.py    pro benchmark DB + confidence/smoothing calibration + example shots
assistant_data/              pro benchmark + calibrated config (generated, small, committed)
examples/                    3 unlabelled 3DSP test shots for the demo
checkpoints/                 put vitpose_B_mix_best.pt here (not in git: 344 MB)
tests/                       model-free unit tests
```

## Quick start (demo)

```bash
git clone https://github.com/<you>/footballer-assistant.git && cd footballer-assistant
pip install -r requirements.txt
# put the checkpoint at checkpoints/vitpose_B_mix_best.pt  (see "Checkpoint" below)
python app.py            # http://127.0.0.1:7860
python app.py --share    # public link, e.g. when running on Kaggle or Colab
```

Runs on GPU if available, otherwise on CPU (slower).

### On Kaggle / Colab
```python
!git clone https://github.com/<you>/footballer-assistant.git
%cd footballer-assistant
!pip install -q gradio ultralytics opencv-python-headless
# Kaggle: attach your checkpoint dataset, then
!python app.py --share --ckpt /kaggle/input/<your-dataset>/vitpose_B_mix_best.pt
```
Turn on Internet in the Kaggle notebook settings, and install packages before importing torch.

## Checkpoint
The 344 MB weights are too large for a normal git push (GitHub's limit is 100 MB per file). Options:
1. **Hugging Face Hub (recommended):** upload `vitpose_B_mix_best.pt` to a model repo, then
   `export FOOTBALLER_HF_REPO=<user>/<repo>`; the app downloads it on first run.
2. Download it manually into `checkpoints/`, or point to it with `FOOTBALLER_CKPT=/path/to/file.pt` or `--ckpt`.
   On Kaggle, an uploaded `.pt` is auto-extracted into a folder; pass that folder and it is repacked automatically.
3. Git LFS (counts against the LFS quota).

### Calibrated config
`assistant_data/config.json` holds the confidence threshold and smoothing choice measured with the model.
Copy the one from the Kaggle `teammates.zip` (same format), or run `python scripts/build_assistant_data.py`
with the checkpoint to regenerate it. Without the model it uses defaults (`low_conf = 0.3`).

## The app, for non-experts
The Gradio app is written for people with no AI or biomechanics background:
- a **Start here** guide, a five-step "How it works" strip and a glossary of every term;
- a plain-language **summary** of the shot, then one tab per feature (① Tracking → ⑤ AI coach), each with
  *What the AI does here*, *Your result in plain words*, *How to read the picture* and optional technical details;
- every number comes with a sentence ("You move the foot slower than 95% of the 200 pro shots"), the pro range and,
  where useful, a rough real-world value;
- coaching tips explain *what we saw*, *why it matters*, *what to do* and a practice drill;
- unclear clips are detected (too few confident joints) and get filming advice instead of unreliable tips.

## Inputs the assistant expects
- ~20 **consecutive** frames at **25 fps** around the shot (about 0.5 s before and after contact).
- Each frame is a crop of **one player**. In the *Upload video* tab, YOLO (`ultralytics`) detects and
  follows the player automatically; without it, film the player close-up.

## Shooting metrics
| metric | meaning |
|---|---|
| Backswing knee angle | smallest kicking-knee angle before the strike (leg loading) |
| Strike knee angle | kicking-knee extension at contact |
| Plant knee angle | support-leg bend at contact |
| Trunk lean | torso tilt from vertical at contact |
| Balance arm | opposite-arm abduction at contact |
| Stance width | ankle separation at contact (torso lengths) |
| Foot speed | peak kicking-ankle speed (torso lengths / s) |

Each metric is ranked against the 200 professional shots. A tip is triggered when it falls outside the pros'
10th-90th percentile.

## Reproduce everything
```bash
python scripts/download_data.py --crowdpose
python scripts/train.py                     # 12 epochs ≈ 4.5 h on a T4 (best was epoch 3, so --epochs 4 is enough;
                                            # the LR schedule changes, so numbers may differ slightly)
python scripts/evaluate.py                  # outputs/evaluation.txt + figures
python scripts/build_assistant_data.py      # calibrates confidence/smoothing with the model, writes validation.json
python -m pytest -q                         # unit tests (no model needed)
```
The train/validation split is deterministic (sorted shots, `random.seed(42)`, first 20 shots = validation),
identical to the original notebooks.

## Python API
```python
from footballer import FootballerAssistant
fa = FootballerAssistant()                              # loads checkpoint + assistant_data
rep = fa.analyse_folder("examples/test_shot_00001", player="Ahmed")
print(fa.coach_text(rep))
fa.to_json(rep)                                         # for a mobile app / REST backend
fa.report_card(rep, save_path="report.png")
rep = fa.analyse_video("my_shot.mp4")                   # video input
```

## Limitations
- Angles are measured in 2D from a single camera view, so they depend on the camera angle. 3D lifting is future work.
- Coaching rules are percentile-based heuristics, not certified coaching or medical advice.
- Shot outcome (on/off target) is not predictable from posture alone in this data (cross-validated AUC ≈ 0.5).

## Data and credits
- [3D Shot Posture Dataset (3DSP)](https://github.com/calvinyeungck/3D-Shot-Posture-Dataset), Apache-2.0
  (Yeung et al., *AutoSoccerPose*, CVPRW 2024). The frames come from SoccerNet broadcast footage.
  `assistant_data/pro_frames` and `examples/` contain small crops from 3DSP.
- [CrowdPose](https://github.com/Jeff-sjtu/CrowdPose) (training only).
- [ViTPose](https://huggingface.co/usyd-community/vitpose-base-simple) via Hugging Face Transformers.
