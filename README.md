# Deepfake image analysis (local demo)

Flask web app around the detector trained in `deepfake_detector.ipynb`
(frozen CLIP ViT-L/14 + logistic regression on ChatGPT-generated faces vs real photos).

## 1. Get the trained model out of Google Drive
In Drive open `MyDrive/deepfake/model/` and download **all files** in it
(at least `detector_config.json` and `clip_lr.npz`). Put them in this project's `model/` folder:

```
deepfake_project/
  app.py  core.py  requirements.txt
  model/detector_config.json
  model/clip_lr.npz
  templates/  static/  docs/
```
If that Drive folder is empty, re-run section 4.4 of the notebook first (it writes the model there).

## 2. VS Code setup
1. Install Python 3.10+ and VS Code (with the Python extension).
2. File > Open Folder... > `deepfake_project`.
3. Terminal > New Terminal, then:

macOS / Linux
```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Windows (PowerShell)
```
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
4. In VS Code press Ctrl+Shift+P > "Python: Select Interpreter" > choose `.venv`.

## 3. Run
```
python app.py
```
Open http://127.0.0.1:5002. The first request downloads CLIP ViT-L/14 (about 1.7 GB, one time).
On CPU an image takes a few seconds; an NVIDIA GPU with CUDA torch is faster.
Port busy? `PORT=5003 python app.py` (Windows: `$env:PORT=5003; python app.py`).

## 4. Using it
- Choose an image, press **Analyse image**.
- **Uncertain band** slider: see `docs/TRAINING_EXPLAINED.md` section 9.
- **Compare against the base models** runs prithivMLmods/Deep-Fake-Detector-v2-Model and
  dima806/deepfake_vs_real_image_detection on the same preprocessed image (first use downloads them).

## 5. Limits (say these out loud in the review)
Image only. Trained on one generator (ChatGPT). Real images were FFHQ portraits only. Tiny test set (42) and no
out-of-distribution test was run. A perfect test score on this data is not proof of real-world accuracy.

## Audio detection
The separate **Audio check** card uses `model/audio_rf.joblib`, a scikit-learn RandomForest trained to classify
one-second voice windows (class 1 = REAL, class 0 = FAKE). Each window is represented by 26 mean features:
chroma, RMS, spectral centroid, bandwidth, rolloff, zero-crossing rate, and MFCC coefficients 1–20. Window
probabilities are averaged for the clip. The audio model has a small training set and may not generalize to
unseen voices, recording conditions, or audio generators (domain shift). Install ffmpeg for audio conversion:
on macOS, run `brew install ffmpeg`.
