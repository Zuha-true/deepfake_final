# Deepfake image and audio analysis

A local Flask research demo with separate **Image** and **Audio** modes. It returns model assessments, not forensic proof that media is authentic or manipulated.

Audio uses one model, **AASIST4**. The two models it replaced, and the fused answer that combined them, were removed from this branch because they could not separate real voices from modern generated speech on our own clips. `docs/APPROACH.md` has that history, and the code is kept on the `full-three-model-audio` branch.

## Requirements and setup

Python 3.10 or later. Audio conversion needs `ffmpeg`.

On macOS:

```bash
brew install ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt torchaudio safetensors
```

On Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt torchaudio safetensors
```

`safetensors` is what the AASIST4 weights load through and `torchaudio` is used by the model's own audio loading. Neither is listed in `requirements.txt`, so install them explicitly as above.

Weights that must already be on disk:

```text
model/
  detector_config.json     image model settings
  clip_lr.npz              image logistic regression
```

The image detector downloads CLIP ViT-L/14 (about 1.7 GB) the first time it loads. The optional image comparison models download on first use (about 350 MB each).

AASIST4 is not stored in the repository. On first use it downloads **2.33 GB** (five inference files) from `lab260/AASIST4` into the Hugging Face cache. Before downloading, `tools/aasist4_score.py` checks free disk and refuses to start if there is less than **3.33 GB** free (the download plus 1 GB headroom). To free the space later:

```bash
rm -rf ~/.cache/huggingface/hub/models--lab260--AASIST4
```

If you already have AASIST4 somewhere else, point the app at it and skip the download:

```bash
AASIST4_MODEL_PATH=/path/to/AASIST4 python app.py
```

Files the audio path no longer uses can be deleted: `audio_model/` (the XLS-R checkpoint, about 1.3 GB) and `model/audio_rf.joblib` (the RandomForest).

## Run locally

```bash
source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
python app.py
```

Open http://127.0.0.1:5002. To use another port, set `PORT`, for example `PORT=5003 python app.py`.

At startup a background thread loads the image model and AASIST4, so the first request is fast. AASIST4 takes about 13 seconds to load on CPU and then stays in memory for the rest of the process. Set `AUDIO_PRELOAD=0` to skip the audio preload and load it on the first audio request instead.

This command starts Flask's local development server, bound to `127.0.0.1`. Public deployment needs a production WSGI server and deployment-specific configuration.

## Repository layout

```text
app.py                 Flask routes for both modes
core.py                image preprocessing, CLIP features, classifier, baselines
audio_detector.py      AASIST4: loading, one threshold, one scoring path
model/                 image model files, model card, metrics
tools/aasist4_score.py AASIST4 loader, disk preflight, scoring and CSV output
templates/index.html   the page, both modes
static/app.js          image mode UI
static/audio.js        audio mode UI
static/style.css       styles
docs/TRAINING_EXPLAINED.md  how the image model was trained
docs/APPROACH.md       how the audio work went, including what failed and why
```

## Models

| Mode | Model | What it is | Decision rule |
|---|---|---|---|
| Image | CLIP ViT-L/14 + logistic regression | frozen CLIP features of the whole image at 224 px, linear classifier | FAKE above 0.4669, UNCERTAIN within ±0.10 |
| Audio | AASIST4, `lab260/AASIST4` | W2V-BERT 2.0 front-end + 8-branch graph-attention AASIST back-end, 581M parameters | FAKE when the fake probability is at least 0.691, its own published threshold |

### Image mode

Upload a JPG, PNG, WEBP, or BMP image. The upload limit is 20 MiB and 20 megapixels. Images are processed in memory. Preprocessing fixes orientation, converts to RGB, resizes and center-crops to 512 × 512, then makes a JPEG quality-95 round trip. The detector scores the whole preprocessed image, resized to 224 × 224, with frozen CLIP ViT-L/14 features and a logistic-regression classifier.

The model returns P(fake). Its validation-selected threshold is approximately 0.467; the default uncertainty band is ±0.10. Scores above the band are labeled FAKE, scores below it REAL, and scores inside it UNCERTAIN. The band can be adjusted in the UI. Scores are not calibrated probabilities.

The optional comparison runs Deep-Fake-Detector-v2 and `deepfake_vs_real_image_detection` on the same preprocessed image.

### Audio mode

Upload or drag a WAV, MP3, M4A, OGG, OPUS, AAC, FLAC, MPEG, or WEBM clip. The app converts it to mono 16 kHz 16-bit WAV with `ffmpeg`, checks that there is at least 3 seconds of audio and that it is not silent, then scores it with AASIST4.

AASIST4 was trained on 26,000 hours of spoofed and genuine speech from 42 sources in more than 40 languages, including commercial text-to-speech and voice conversion systems. That breadth is why it works on generators the older models had never seen.

What happens to a clip:

1. Convert to mono 16 kHz.
2. Pre-emphasis 0.97, then a window of 64,600 samples (about 4.04 seconds). Shorter clips are looped up to that length. A longer clip is judged on its first window; the page says so.
3. W2V-BERT 2.0 log-mel features, then the graph-attention back-end.

The model outputs a logit, not a probability. Higher means more likely genuine. Its published equal-error-rate threshold is **-0.8046875**, which as a fake probability is **0.691**. The page shows both numbers, and the app judges clips at 0.691, not at a common 0.5.

CPU time on our machine: about 0.7 to 1.3 seconds per clip after the model is loaded, plus a fraction of a second for the ffmpeg conversion.

## API endpoints

- `POST /api/analyse` accepts an image in multipart form field `file` and returns the image score, verdict, and optional baseline results.
- `POST /api/analyse_audio` accepts audio in multipart form field `file` and returns:

  ```json
  {"verdict": "FAKE", "fake_probability": 0.9989, "bonafide_score": 0.0011,
   "threshold": 0.691, "logit": -6.8113, "logit_threshold": -0.8047,
   "model": "lab260/AASIST4", "model_key": "aasist4",
   "analysed_seconds": 4.04, "duration_seconds": 6.0, "seconds": 0.94}
  ```

  Invalid, too short or silent audio returns JSON with an `error` field and HTTP 400. A model that cannot load returns HTTP 503 and the reason goes to the server log.

Both endpoints are subject to the app's 20 MiB request limit.

## Measured results

### Image model

Test set: 85 held-out images (55 fake, 30 real).

| Model | Accuracy | Precision | Recall | F1 | AUC | False-positive rate |
|---|---|---|---|---|---|---|
| Our model (CLIP + LR) | 98.8% | 98.2% | 100% | 0.991 | 1.000 | 3.3% (1 of 30) |
| Deep-Fake-Detector-v2 (prithivMLmods) | 62.4% | 65.8% | 87.3% | 0.750 | 0.655 | 83.3% |
| deepfake_vs_real_image_detection (dima806) | 35.3% | 50.0% | 14.5% | 0.225 | 0.272 | 26.7% |

95% confidence interval on our accuracy: 96.5% to 100%. No test image fell in the UNCERTAIN band. The test set is small and comes from one image generator; see the limitations.

### Audio model on our own clips

Nine clips: five generated, four genuine. Fake probability is shown; FAKE is called at AASIST4's own threshold of 0.691.

| Clip | Fake probability | Verdict |
|---|---|---|
| fake_11 | 0.9989 | FAKE |
| fake2 | 0.8390 | FAKE |
| fake3 | 0.9650 | FAKE |
| voicemaker | 0.9995 | FAKE |
| ttsmaker | 0.9995 | FAKE |
| genuine, four clips | 0.0354, 0.0379, 0.0228, 0.1657 | REAL |

Nine of nine correct, and the classes are far apart: the worst genuine clip sits at 0.166, the weakest generated clip at 0.839. The per-clip mapping of the four genuine scores was not recorded against the clip names.

The two models this replaced scored 6 of 8 and 4 of 7 on the same clips, and the fused answer 7 of 8. `docs/APPROACH.md` has those tables and why they failed.

### Why the older models struggle, in published numbers

Equal error rate, lower is better.

| System | Pooled EER over 15 public test sets |
|---|---|
| AASIST4 | 4.05% |
| XLSR-SLS | 16.29% |
| XLSR-TCM | 17.19% |
| Wav2Vec2-AASIST | 18.93% |
| Nes2Net | 22.70% |

Source: the AASIST4 model card. On the older ASVspoof 2019 LA benchmark the same systems all score under 1%, which is why that generation looked solved and then broke on real-world audio. The Speech Anti-Spoofing Arena leaderboard (December 2026) has AASIST4 first at 2.138%.

## Limitations

- The image model was trained on one generator (ChatGPT/DALL·E faces) with FFHQ and the project's own photos as real. The 85-image test set is small and no out-of-distribution test was run.
- The audio results come from nine clips from one project. That is enough to rule out a model that is blind to a whole generator, and not enough to claim an accuracy figure.
- AASIST4 is the best model here, not a solved detector. Its own card lists weak spots: commercial generators such as OpenAI, Voicemaker and ElevenLabs voices at 9 to 14% EER on VoiceWukong English, ASVspoof 5 adversarial attacks at 10.8%, unit-selection synthesis at 16.3%. It looks at about 4 seconds at a time, and it does not cover partially spoofed audio, singing, replay or streaming.
- Scores are not calibrated probabilities. AASIST4 outputs a logit whose threshold transfers only approximately between domains; its own card says to tune the threshold on labelled data from your own domain.
- Neither mode is forensic proof. Both return a model's opinion on one file.

## Reproducing the numbers

Score a folder with AASIST4 and write a CSV (downloads the weights once, checks disk first):

```bash
python tools/aasist4_score.py --folder path/to/clips --out aasist4.csv
python tools/aasist4_score.py --check path/to/one_genuine.wav path/to/one_generated.wav
```

`--check` takes one file of each class and confirms the direction of the score, which is worth doing once on a new machine.

## Licence note

AASIST4 weights are **CC BY-NC 4.0**: non-commercial use only, attribution required. That is fine for a research demo and a final-year project; it is not fine for a commercial product. Check the licence of CLIP before any redistribution.

## Data and further reading

- `docs/APPROACH.md` for the full history, including the approaches that failed and why.
- `docs/TRAINING_EXPLAINED.md` for how the image model was trained.
- `model/model_card.md` and `model/metrics.json` for the image model's numbers.
