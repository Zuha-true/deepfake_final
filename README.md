# Deepfake image and audio analysis

A local Flask research demo with separate **Image** and **Audio** modes. It returns model assessments, not forensic proof that media is authentic or manipulated.

## Requirements and setup

Use Python 3.10 or later. Audio conversion requires `ffmpeg`.

On macOS:

```bash
brew install ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Ensure the `model/` folder contains:

```text
model/
  detector_config.json
  clip_lr.npz
  audio_rf.joblib
```

The image detector downloads CLIP ViT-L/14 weights (about 1.7 GB) the first time it loads. Audio detection uses the local RandomForest model. The optional image comparison models download on first use (about 350 MB each).

## Run locally

```bash
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python app.py
```

Open http://127.0.0.1:5002. To use another port, set `PORT`, for example `PORT=5003 python app.py`.

This command starts Flask's local development server, bound to `127.0.0.1`. Public deployment needs a production WSGI server and deployment-specific configuration.

## Image mode

Upload a JPG, PNG, WEBP, or BMP image. The upload limit is 20 MiB and 20 megapixels. Images are processed in memory. Preprocessing fixes orientation, converts to RGB, resizes and center-crops to 512 × 512, then makes a JPEG quality-95 round trip. The detector scores the whole preprocessed image, resized to 224 × 224, with frozen CLIP ViT-L/14 features and a logistic-regression classifier.

The model returns P(fake). Its validation-selected threshold is approximately 0.467; the default uncertainty band is ±0.10. Scores above the band are labeled FAKE, scores below it REAL, and scores inside it UNCERTAIN. The band can be adjusted in the UI. Scores are not calibrated probabilities.

The optional comparison runs Deep-Fake-Detector-v2 and `deepfake_vs_real_image_detection` on the same preprocessed image.

## Audio mode

Audio mode supports file upload and drag-and-drop, with preview playback before analysis. It does not record from the microphone. Supported formats include WAV, MP3, M4A, OGG, OPUS, AAC, FLAC, MPEG, and WEBM. The app converts an upload to mono 22,050 Hz WAV with `ffmpeg`, trims leading and trailing silence, and splits the remaining audio into non-overlapping one-second windows. Any incomplete final window is dropped.

The model at `model/audio_rf.joblib` is a scikit-learn RandomForest saved with an ordered list of 26 features. Each window uses means for chroma STFT, RMS, spectral centroid, spectral bandwidth, rolloff, zero-crossing rate, and MFCC coefficients 1–20. The app averages the windows' REAL probabilities; class 1 means REAL and class 0 means FAKE. The displayed confidence is the higher of the REAL and FAKE probabilities.

Use at least 3 seconds of speech; 5 to 8 seconds is recommended. Conversion needs `ffmpeg` installed and available on the server's PATH. Temporary audio files are deleted after processing.

## Data and limitations

The image model card reports 366 ChatGPT-generated fake faces, 110 real FFHQ portraits and 92 own real photos (568 images total): 397 training, 86 validation, and 85 test images. On the 85 test images accuracy was 98.8% (95% CI 96–100%), recall on fakes 100% (55/55), and false-positive rate 3.3% (1 of 30 reals, an FFHQ image); no test image fell in the UNCERTAIN band. The test set is small and not evidence of real-world accuracy. The model was trained on one image generator, real images are FFHQ plus the project's own photos, and no out-of-distribution evaluation was run. It may behave differently on other generators, real-world portrait sources, compression, or non-face images. See [model/model_card.md](model/model_card.md) and [docs/TRAINING_EXPLAINED.md](docs/TRAINING_EXPLAINED.md).

The audio model is described as having a small training set, but this repository does not document its dataset, split, or evaluation metrics. Performance on unseen speakers, recording conditions, languages, and audio generators is unknown.

## API endpoints

- `POST /api/analyse` accepts an image in multipart form field `file` and returns the image score, verdict, and optional baseline results.
- `POST /api/analyse_audio` accepts audio in multipart form field `file` and returns `label`, `confidence`, `real_probability`, and `windows_analysed`. Invalid or too-short audio returns JSON with an `error` field and HTTP 400.

Both endpoints are subject to the app's 20 MiB request limit.
