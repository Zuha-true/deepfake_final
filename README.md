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

### Audio model on a public labelled set

The full `garystafford/deepfake-audio-detection` set, scored with `tools/aasist4_score.py` on CPU at AASIST4's own threshold: logit -0.8047, a fake probability of 0.691. 1,866 clips, 933 generated and 933 genuine, English, 16 kHz mono FLAC, 2.5 to 13 seconds each.

| Measure | Result |
|---|---|
| Generated clips caught | 927 of 933 (99.4%) |
| Generated clips missed | 6 |
| Genuine clips left alone | 886 of 933 |
| Genuine clips flagged as fake | 47 (5.0% false-positive rate) |
| Accuracy | 97.2% (1,813 of 1,866) |
| Precision | 95.2% |
| Recall | 99.4% |
| Mean fake probability, generated clips | 0.9891 |
| Mean fake probability, genuine clips | 0.2171 |

Per generator, caught out of total, using the dataset card's own names for the filename prefixes (`el_`, `sp_`, `po_`, `lv_`, `hg_`, `hu_`):

| Generator | Prefix | Caught |
|---|---|---|
| ElevenLabs voice synthesis | `el_` | 171 of 173 |
| Speechify TTS | `sp_` | 210 of 211 |
| Amazon Polly TTS | `po_` | 207 of 209 |
| Luvvoice TTS | `lv_` | 155 of 156 |
| Hexgrad Kokoro TTS | `hg_` | 68 of 68 |
| Hume AI TTS | `hu_` | 116 of 116 |

Source for the generator names and counts: the dataset card at https://huggingface.co/datasets/garystafford/deepfake-audio-detection. The card states that all 933 genuine clips come from 14 YouTube recordings (`yt_*`), so the genuine half of this evaluation is YouTube speech, not studio recordings or phone calls.

Read the two rates together. The model caught 99.4% of generated speech, and it also called 5% of genuine speech fake, 47 clips out of 933. For a tool that is one signal in a decision, that second number is the one that decides whether it is usable: one in twenty real recordings would be flagged.

### Direction check on our own clips

Before the public set, the model was checked on nine clips from this project: five generated and four genuine. AASIST4 called all nine correctly, at the same threshold.

| Clip | Fake probability | Verdict |
|---|---|---|
| fake_11 | 0.9989 | FAKE |
| fake2 | 0.8390 | FAKE |
| fake3 | 0.9650 | FAKE |
| voicemaker | 0.9995 | FAKE |
| ttsmaker | 0.9995 | FAKE |
| genuine, four clips | 0.0354, 0.0379, 0.0228, 0.1657 | REAL |

That check is what ruled out a model that is blind to a whole generator, and it is why AASIST4 replaced the earlier models: they scored 6 of 8 and 4 of 7 on the same clips, and the fused answer 7 of 8. `docs/APPROACH.md` has those tables and why they failed.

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
- The audio numbers come from one public set, in one language, at one sample rate, with clips of 2.5 to 13 seconds. The 97.2% is an accuracy on that set, not a general accuracy, and no second set has been run yet.
- 5% of the genuine clips in that set were flagged fake, 47 of 933. On a set where a false accusation matters more than a missed fake, that rate is the number to look at, and the threshold can be moved to trade one error for the other.
- The genuine half of that set is YouTube speech, from 14 source recordings, cut into chunks. It is not studio audio, not phone audio, and not a recording made on a laptop microphone, so real-world false positives may be higher or lower than 5%.
- The six missed generated clips are spread across ElevenLabs (2), Amazon Polly (2), Speechify (1) and Luvvoice (1). ElevenLabs was the generator that defeated the earlier models completely, and it is still the weakest here, at 171 of 173.
- AASIST4 is the best model here, not a solved detector. Its own card lists weak spots: commercial generators such as OpenAI, Voicemaker and ElevenLabs voices at 9 to 14% EER on VoiceWukong English, ASVspoof 5 adversarial attacks at 10.8%, unit-selection synthesis at 16.3%. It looks at about 4 seconds at a time, and it does not cover partially spoofed audio, singing, replay or streaming.
- Scores are not calibrated probabilities. AASIST4 outputs a logit whose threshold transfers only approximately between domains; its own card says to tune the threshold on labelled data from your own domain.
- Neither mode is forensic proof. Both return a model's opinion on one file.

## Reproducing the numbers

The public-set evaluation above was produced with two commands, on CPU, in about 13 minutes for the 1,866 clips:

```bash
hf download garystafford/deepfake-audio-detection --repo-type dataset --local-dir ~/data/garystafford
python tools/aasist4_score.py --folder ~/data/garystafford/data --out garystafford.csv
```

Score any other folder the same way (the weights download once, after a free-disk check):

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
