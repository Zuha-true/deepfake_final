"""Audio deepfake detection with a choice of two models (one runs per request, scores are not combined).

- "xlsr": XLS-R + AASIST (eliya/forensics_0.3B_xlsr_wild_deepfake_classifier), code unchanged in
  audio_model/. Scores the 5-second centre segment, mono 16 kHz, peak-normalised.
  FAKE if fake_probability >= 0.5. This is the default and behaves exactly as before.
- "rf": RandomForest (model/audio_rf.joblib) on 26 librosa features (chroma, RMS, spectral
  centroid/bandwidth/rolloff, ZCR, 20 MFCC means) per 1-second window at 22.05 kHz, averaged
  over the silence-trimmed clip. FAKE if fake_probability >= 0.5, as in the original RF code.
"""
import gc
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent
AUDIO_MODEL_DIR = Path(os.environ.get("AUDIO_MODEL_DIR", HERE / "audio_model"))
CHECKPOINT = Path(os.environ.get("AUDIO_CHECKPOINT", AUDIO_MODEL_DIR / "checkpoint_epoch_4.safetensors"))
MODEL_NAME = "eliya/forensics_0.3B_xlsr_wild_deepfake_classifier"

SAMPLE_RATE = 16000
SEGMENT_SECONDS = 5.0
MIN_SECONDS = 3.0
THRESHOLD = 0.5  # same rule as inference.py: fake_probability >= 0.5 -> FAKE

RF_PATH = Path(os.environ.get("AUDIO_RF_PATH", HERE / "model" / "audio_rf.joblib"))
RF_SAMPLE_RATE = 22050
RF_WINDOW = RF_SAMPLE_RATE  # 1-second windows, as in training
RF_MODEL_NAME = "RandomForest (librosa MFCC + spectral features)"

MODELS = {"xlsr": MODEL_NAME, "rf": RF_MODEL_NAME}
DEFAULT_MODEL = "xlsr"
ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a", "aac", "opus", "webm", "mpeg"}


class AudioModelUnavailable(RuntimeError):
    """The model could not be loaded (missing files, packages or backbone download)."""


_load_lock = threading.Lock()
_infer_lock = threading.Lock()
_state = {"model": None, "device": None, "inference": None, "rf": None}


def _import_inference():
    """Import audio_model/inference.py (which does `from model import DeepfakeDetector`)."""
    if _state["inference"] is None:
        path = str(AUDIO_MODEL_DIR)
        if path not in sys.path:
            sys.path.insert(0, path)
        import inference  # noqa: E402  (audio_model/inference.py)
        _state["inference"] = inference
    return _state["inference"]


def _download_checkpoint():
    """Fetch the checkpoint (1.26 GB) from Hugging Face into its expected path, once.

    The file is too large for git, so a fresh clone gets it here on first use.
    """
    if os.environ.get("AUDIO_CHECKPOINT"):
        raise AudioModelUnavailable(f"Audio checkpoint not found at {CHECKPOINT} (set by AUDIO_CHECKPOINT).")
    try:
        from huggingface_hub import hf_hub_download
    except ModuleNotFoundError as exc:
        raise AudioModelUnavailable("huggingface_hub is missing. Run `pip install -r requirements.txt`.") from exc
    logger.info("Audio checkpoint missing: downloading %s from %s (about 1.3 GB)...", CHECKPOINT.name, MODEL_NAME)
    print(f"Downloading audio checkpoint {CHECKPOINT.name} from Hugging Face (about 1.3 GB, first run only)...")
    try:
        hf_hub_download(MODEL_NAME, CHECKPOINT.name, local_dir=str(CHECKPOINT.parent))
    except Exception as exc:
        raise AudioModelUnavailable(
            f"Could not download the audio checkpoint ({exc}). Download {CHECKPOINT.name} from "
            f"https://huggingface.co/{MODEL_NAME} and put it in {CHECKPOINT.parent}.") from exc
    if not CHECKPOINT.exists():
        raise AudioModelUnavailable(f"Download finished but {CHECKPOINT} is still missing.")


def get_model():
    """Load the detector once and reuse it for every request."""
    with _load_lock:
        if _state["model"] is not None:
            return _state["model"], _state["device"]
        if not CHECKPOINT.exists():
            _download_checkpoint()
        try:
            import torch
            inference = _import_inference()
            from model import DeepfakeDetector
        except ModuleNotFoundError as exc:
            raise AudioModelUnavailable(
                f"Audio model dependencies are missing ({exc.name}). Run `pip install -r requirements.txt`.") from exc
        except ImportError as exc:
            raise AudioModelUnavailable(f"Could not import the audio model code: {exc}") from exc

        t0 = time.time()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        # DeepfakeDetector() fetches the facebook/wav2vec2-xls-r-300m backbone (~1.2 GB) on first run.
        model = DeepfakeDetector().to(device).eval()
        # Absolute path, so inference.load_state_dict finds the local file and never downloads it.
        model.load_state_dict(inference.load_state_dict(str(CHECKPOINT)), strict=False)
        gc.collect()  # release the temporary 1.26 GB state dict straight away
        _state["model"], _state["device"] = model, device
        logger.info("Audio model loaded on %s in %.1fs", device, time.time() - t0)
        return model, device


def get_rf():
    """Load the RandomForest and its feature order once."""
    with _load_lock:
        if _state["rf"] is None:
            if not RF_PATH.exists():
                raise AudioModelUnavailable(f"RandomForest model not found at {RF_PATH}.")
            try:
                import joblib
            except ModuleNotFoundError as exc:
                raise AudioModelUnavailable(f"Audio model dependencies are missing ({exc.name}).") from exc
            rf, features = joblib.load(RF_PATH)
            # Class 1 is REAL in the training labels; look up its column rather than assume it.
            real_col = list(rf.classes_).index(1)
            _state["rf"] = (rf, list(features), real_col)
            logger.info("RandomForest audio model loaded (%d trees)", rf.n_estimators)
        return _state["rf"]


def load_all():
    """Load both models (used by the app's preload thread) so either choice answers quickly."""
    get_rf()
    get_model()


def import_model_code():
    """Import torch/transformers and the model code. Call this from the main thread before any
    worker thread starts: transformers resolves its classes lazily, and two threads importing it
    at the same time can fail with "cannot import name 'Wav2Vec2Model' from 'transformers'"."""
    _import_inference()


def _decode(path):
    """Decode an audio file to a float32 tensor (channels, samples) and its sample rate.

    soundfile handles WAV, FLAC, OGG and MP3 directly; other formats (M4A, AAC, WEBM...)
    are converted to WAV with ffmpeg when it is installed.
    """
    import numpy as np
    import soundfile as sf
    import torch

    def read(p):
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)  # (frames, channels)
        return torch.from_numpy(np.ascontiguousarray(data.T)), sr

    try:
        return read(path)
    except Exception:
        pass
    if shutil.which("ffmpeg") is None:
        raise ValueError("This audio file could not be read. Use WAV or MP3, or install ffmpeg for other formats.")
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:a", "pcm_f32le", wav_path],
                       check=True, capture_output=True, timeout=60)
        return read(wav_path)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, RuntimeError, OSError):
        raise ValueError("This audio file could not be read. It may be corrupted or in an unsupported format.")
    finally:
        Path(wav_path).unlink(missing_ok=True)


def _prepare(wav, orig_sr):
    """Same steps as audio_model/inference.py load_audio(), applied to an already-decoded tensor."""
    import torchaudio

    if wav.shape[0] > 1:
        wav = wav.mean(0, keepdim=True)
    wav = wav.squeeze(0)
    if orig_sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, orig_sr, SAMPLE_RATE)
    wav = wav / (wav.abs().max() + 1e-8)
    n, cur = int(SEGMENT_SECONDS * SAMPLE_RATE), wav.shape[0]
    if cur < n:
        wav = wav.repeat((n + cur - 1) // cur)[:n]
    elif cur > n:
        s = (cur - n) // 2
        wav = wav[s:s + n]
    return wav


def analyse_audio(file_storage, model=DEFAULT_MODEL):
    """Score an uploaded audio file with one model ("xlsr" or "rf").

    Raises ValueError for bad input, AudioModelUnavailable for model problems.
    """
    if model not in MODELS:
        raise ValueError(f"Unknown audio model '{model}'. Choose one of: {', '.join(MODELS)}.")
    filename = file_storage.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported audio type. Use WAV or MP3 (FLAC, OGG, M4A, AAC, OPUS, WEBM also accepted).")

    t0 = time.time()
    fd, tmp_path = tempfile.mkstemp(suffix="." + ext)
    try:
        with os.fdopen(fd, "wb") as out:
            shutil.copyfileobj(file_storage.stream, out)
        if os.path.getsize(tmp_path) == 0:
            raise ValueError("The uploaded audio file is empty.")
        wav, sr = _decode(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    duration = wav.shape[-1] / sr if sr else 0.0
    if duration < MIN_SECONDS:
        raise ValueError(f"Audio is too short ({duration:.1f} s). Please use at least {MIN_SECONDS:.0f} seconds of speech.")
    if float(wav.abs().max()) < 1e-4:
        raise ValueError("The audio appears to be silent.")

    scores = score_waveform(wav, sr, model)
    scores.update(duration_seconds=round(duration, 2), seconds=round(time.time() - t0, 2))
    return scores


def _score_xlsr(wav, sr):
    """Fake probability from the XLS-R + AASIST model."""
    import torch
    model, device = get_model()
    segment = _prepare(wav, sr)
    with _infer_lock, torch.no_grad():
        logit = model(segment.unsqueeze(0).to(device)).float()
    return 1.0 - float(torch.sigmoid(logit).item())


def _rf_window_features(y, features):
    """The 26 window means in the RandomForest's named feature order (same as training)."""
    import librosa
    import numpy as np
    sr = RF_SAMPLE_RATE
    f = {
        "chroma_stft": float(np.mean(librosa.feature.chroma_stft(y=y, sr=sr))),
        "rms": float(np.mean(librosa.feature.rms(y=y))),
        "spectral_centroid": float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))),
        "spectral_bandwidth": float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))),
        "rolloff": float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))),
        "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(y=y))),
    }
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    f.update({f"mfcc{i + 1}": float(np.mean(mfcc[i])) for i in range(20)})
    return [f[name] for name in features]


def _score_rf(wav, sr):
    """Fake probability from the RandomForest, averaged over 1-second windows.

    Returns (None, 0) when less than one second of speech is left after silence trimming.
    """
    import librosa
    import numpy as np
    import pandas as pd
    rf, features, real_col = get_rf()
    y = wav.mean(0).numpy().astype(np.float32)
    if sr != RF_SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=RF_SAMPLE_RATE)
    y, _ = librosa.effects.trim(y, top_db=25)
    count = len(y) // RF_WINDOW
    if count == 0:
        return None, 0
    rows = [_rf_window_features(y[i * RF_WINDOW:(i + 1) * RF_WINDOW], features) for i in range(count)]
    proba = rf.predict_proba(pd.DataFrame(rows, columns=features, dtype=np.float64))
    return 1.0 - float(np.mean(proba[:, real_col])), count


def score_waveform(wav, sr, model=DEFAULT_MODEL):
    """Score a decoded (channels, samples) tensor with the chosen model only."""
    if model == "rf":
        fake, windows = _score_rf(wav, sr)
        if fake is None:
            raise ValueError("Less than 1 second of speech is left after removing silence, so the "
                             "RandomForest cannot score this clip. Use a longer clip or the XLS-R model.")
        analysed = {"analysed_seconds": float(windows), "windows": windows}
    else:
        fake = _score_xlsr(wav, sr)
        analysed = {"analysed_seconds": round(min(wav.shape[-1] / sr, SEGMENT_SECONDS), 2)}
    return {
        "verdict": "FAKE" if fake >= THRESHOLD else "BONAFIDE",
        "fake_probability": round(fake, 4),
        "bonafide_score": round(1.0 - fake, 4),
        "threshold": THRESHOLD,
        "model_key": model,
        "model": MODELS[model],
        **analysed,
    }
