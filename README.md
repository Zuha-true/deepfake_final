# Deepfake image and audio analysis

A local Flask research demo with separate **Image** and **Audio** modes. It returns model assessments, not forensic proof that media is authentic or manipulated.

## How to run the website

### 1. Requirements

- Python 3.10 or later (tested with 3.12, torch 2.8 CPU, torchaudio 2.8).
- About 8 GB of free RAM and about 5 GB of disk for model weights. A GPU is optional; CUDA is used automatically if available.
- Internet access on the first run only, to download the backbone weights (see step 3).
- `ffmpeg` is optional. It is only needed for audio formats other than WAV, MP3, FLAC and OGG.

### 2. Install (first time only)

Windows (PowerShell), from the project folder:

```powershell
cd path\to\deepfake_final
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS / Linux:

```bash
cd path/to/deepfake_final
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.venv\Scripts\python app.py` directly without activating.

### 3. Check the model files

```text
model/                              # image model (in git)
  detector_config.json
  clip_lr.npz
audio_model/                        # audio model
  inference.py
  model.py
  config.json
  checkpoint_epoch_4.safetensors    # 1.26 GB, NOT in git: downloaded automatically on first run
```

If `audio_model/checkpoint_epoch_4.safetensors` is missing, the app downloads it from https://huggingface.co/eliya/forensics_0.3B_xlsr_wild_deepfake_classifier on first start (about 1.3 GB, once); you can also download it by hand and put it there. On first use, the app also downloads and caches these from Hugging Face:

- Image: `openai/clip-vit-large-patch14` (about 1.7 GB). The two optional comparison models are about 350 MB each.
- Audio: `facebook/wav2vec2-xls-r-300m` (about 1.2 GB).

### 4. Start the server

```powershell
.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
python app.py
```

Then open http://127.0.0.1:5002 in a browser. The audio model loads in the background when the server starts. The first audio analysis can take a few minutes on a fresh machine (backbone download); after that, each clip takes about 10 seconds on CPU. Stop the server with `Ctrl+C`.

Optional environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `5002` | Port to listen on (PowerShell: `$env:PORT=5003; python app.py`) |
| `MODEL_DIR` | `model/` | Folder with the image model |
| `AUDIO_CHECKPOINT` | `audio_model/checkpoint_epoch_4.safetensors` | Path to the audio checkpoint |
| `AUDIO_RF_PATH` | `model/audio_rf.joblib` | RandomForest AI-voice detector |
| `AUDIO_PRELOAD` | `1` | Set to `0` to load the audio model on the first audio request instead of at start-up |

### 5. Use and test it

- **Image:** select *Image*, choose a JPG, PNG, WEBP or BMP file, and press *Analyse image*.
- **Audio:** select *Audio*, choose or drag in a WAV or MP3 clip of at least 3 seconds, and press *Analyse audio*.

Test the APIs from a terminal (Windows uses `curl.exe`):

```powershell
curl.exe -F "file=@C:\path\to\photo.jpg" http://127.0.0.1:5002/api/analyse
curl.exe -F "file=@C:\path\to\clip.wav"  http://127.0.0.1:5002/api/analyse_audio
```

Flask's development server is bound to `127.0.0.1` and is meant for local use. Public deployment needs a production WSGI server and deployment-specific configuration.

### Troubleshooting

- **"The paging file is too small" / out of memory:** close other heavy programs. Both models together need several GB of RAM, so do not run `inference.py` separately while the server is running.
- **"The audio model is not available on the server":** the server console shows the reason, usually a missing checkpoint in `audio_model/` or a failed backbone download.
- **"Model not loaded" banner on the page:** `model/detector_config.json` or `model/clip_lr.npz` is missing.

## Image mode

Upload a JPG, PNG, WEBP, or BMP image. The upload limit is 20 MiB and 20 megapixels. Images are processed in memory. Preprocessing fixes orientation, converts to RGB, resizes and center-crops to 512 × 512, then makes a JPEG quality-95 round trip. The detector scores five 224 × 224 crops with frozen CLIP ViT-L/14 features and a logistic-regression classifier.

The model returns P(fake). Its validation-selected threshold is approximately 0.504; the default uncertainty band is ±0.10. Scores above the band are labeled FAKE, scores below it REAL, and scores inside it UNCERTAIN. The band can be adjusted in the UI. Scores are not calibrated probabilities.

The optional comparison runs Deep-Fake-Detector-v2 and `deepfake_vs_real_image_detection` on the same preprocessed image.

## Audio mode

Audio mode uses the speech deepfake detector `eliya/forensics_0.3B_xlsr_wild_deepfake_classifier` (wav2vec2 XLS-R 300M backbone + AASIST pooling). Its code and weights live in `audio_model/`:

```text
audio_model/
  inference.py                     # original model inference script (unchanged)
  model.py                         # model architecture (unchanged)
  config.json
  checkpoint_epoch_4.safetensors   # 1.26 GB, git-ignored: copy it here manually
```

Set `AUDIO_CHECKPOINT` to load the checkpoint from another path. The first load also downloads the `facebook/wav2vec2-xls-r-300m` backbone (about 1.2 GB) from Hugging Face. The server loads the model once in a background thread at start-up and keeps it in memory; set `AUDIO_PRELOAD=0` to load it on the first audio request instead.

Upload or drag-and-drop a WAV or MP3 file (FLAC and OGG also work; M4A, AAC, OPUS, WEBM and MPEG need `ffmpeg` on PATH). The clip must be at least 3 seconds long. Following `inference.py`, the audio is converted to mono, resampled to 16 kHz, peak-normalised and reduced to its central 5 seconds; shorter clips are repeated to 5 seconds. The model outputs `bonafide_score = sigmoid(logit)` and `fake_probability = 1 - bonafide_score`; the verdict is FAKE when `fake_probability >= 0.5`, otherwise BONAFIDE. Uploads are written to a temporary file only while being decoded and are deleted straight afterwards.

### Choosing the audio model

Before pressing *Analyse audio*, pick the model with the **Audio model** switch. Only the chosen model runs, and its own score sets the verdict; the two models' scores are not combined.

- **XLS-R (wav2vec2)** is the default and works as described above.
- **RandomForest** (`model/audio_rf.joblib`) computes 26 librosa features (chroma, RMS, spectral centroid/bandwidth/rolloff, zero-crossing rate and 20 MFCC means) for each full 1-second window at 22.05 kHz after silence trimming, then averages the windows. The verdict is FAKE when its fake probability is at least 0.5. Clips with less than 1 second of speech after trimming are rejected. On local test clips it scored genuine human voice notes 0.74–0.98 fake, so treat its REAL/FAKE calls with caution.

To compare both models on your own labelled clips:

```
python tools/evaluate_audio_ensemble.py --real path/to/real_clips --fake path/to/fake_clips
```

## Data and limitations

The image model card reports 176 ChatGPT-generated fake faces and 110 real FFHQ portraits (286 images total): 200 training, 44 validation, and 42 test images. The test score was 100% on those 42 images, but that small test is not evidence of real-world accuracy. The model was trained on one image generator, real images came from FFHQ, and no out-of-distribution evaluation was run. It may behave differently on other generators, real-world portrait sources, compression, or non-face images. See [model/model_card.md](model/model_card.md) and [docs/TRAINING_EXPLAINED.md](docs/TRAINING_EXPLAINED.md).

The audio model is a third-party checkpoint (`eliya/forensics_0.3B_xlsr_wild_deepfake_classifier`); this repository does not include its training data or evaluation. It scores only 5 seconds of each clip, and performance on unseen speakers, languages, recording conditions and newer voice generators is not established here.

## API endpoints

- `POST /api/analyse` accepts an image in multipart form field `file` and returns the image score, verdict, and optional baseline results.
- `POST /api/analyse_audio` accepts audio in multipart form field `file` and an optional field `model` (`xlsr`, the default, or `rf`), and returns `verdict` (FAKE or BONAFIDE), `fake_probability`, `bonafide_score`, `threshold`, `model_key` (`xlsr` or `rf`), `windows` (RandomForest only), `duration_seconds`, `analysed_seconds`, `model` and `seconds`. Invalid, corrupted, silent or too-short audio returns JSON with an `error` field and HTTP 400; a missing or unloadable model returns HTTP 503.

Both endpoints are subject to the app's 20 MiB request limit.
