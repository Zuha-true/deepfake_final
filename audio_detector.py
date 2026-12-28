"""Audio deepfake detection with a choice of two models (one runs per request, scores are not combined).

- "xlsr": XLS-R + AASIST (eliya/forensics_0.3B_xlsr_wild_deepfake_classifier), code unchanged in
  audio_model/. Scores the 5-second centre segment, mono 16 kHz, peak-normalised.
  FAKE if fake_probability >= 0.5. This is the default and behaves exactly as before.
- "rf": RandomForest (model/audio_rf.joblib) on 26 librosa features (chroma, RMS, spectral
  centroid/bandwidth/rolloff, ZCR, 20 MFCC means) per 1-second window at 22.05 kHz, averaged
  over the silence-trimmed clip. FAKE if fake_probability >= 0.5, as in the original RF code.
"""
import gc
import importlib.util
import logging
import math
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
THRESHOLD = 0.5  # the one audio cut: fake_probability >= 0.5 -> FAKE, used by every
                # audio verdict (XLS-R, RandomForest and the fused answer)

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
_state = {"model": None, "device": None, "inference": None, "rf": None, "aasist4": None}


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
        "verdict": "FAKE" if fake >= THRESHOLD else "REAL",
        "fake_probability": round(fake, 4),
        "bonafide_score": round(1.0 - fake, 4),
        "threshold": THRESHOLD,
        "model_key": model,
        "model": MODELS[model],
        **analysed,
    }


# --- fused audio answer ---------------------------------------------------
# Both models score the same clip and their fake scores are pooled in
# log-odds. Weights default to XLS-R 3 : RandomForest 1 and can be changed
# with AUDIO_FUSION_WEIGHTS="xlsr=3,rf=1". XLS-R is required; the
# RandomForest may abstain when too little speech is left after trimming.

FUSED_KEY = "fused"
AASIST4_KEY = "aasist4"
AASIST4_MODEL = "lab260/AASIST4"
AASIST4_WEIGHT = 3.0
FUSED_WEIGHTS = {"aasist4": AASIST4_WEIGHT, "xlsr": 1.0, "rf": 1.0}


def fusion_weights():
    """Weights for the fused verdict, from AUDIO_FUSION_WEIGHTS or the defaults."""
    weights = dict(FUSED_WEIGHTS)
    raw = os.environ.get("AUDIO_FUSION_WEIGHTS", "").strip()
    for part in (piece.strip() for piece in raw.split(",") if piece.strip()):
        name, _, value = part.partition("=")
        try:
            weights[name.strip()] = float(value)
        except ValueError as exc:
            raise ValueError(
                f"AUDIO_FUSION_WEIGHTS must be name=number pairs, got {part!r}"
            ) from exc
    return weights


def _logit(p):
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def fuse_fake_scores(scores, weights):
    """Pool fake scores in log-odds, weighted. A None score abstains."""
    pairs = [
        (float(weights.get(name, 1.0)), float(score))
        for name, score in scores.items()
        if score is not None and float(weights.get(name, 1.0)) > 0
    ]
    if not pairs:
        return None
    total = sum(weight for weight, _ in pairs)
    pooled = sum(weight * _logit(score) for weight, score in pairs) / total
    return _sigmoid(pooled)


def analyse_audio_fused(file_storage):
    """Score the clip with every audio model and return one fused answer.

    AASIST4 carries the most weight because it is the only one that separated
    real voices from generated speech on our own clips. Each model's own
    decision point is moved to 0.5 before pooling, so AASIST4 is not quietly
    judged at a stricter cut than the one it publishes.

    Keeps every field analyse_audio returns, so the page keeps working, and
    adds the individual scores under "models".
    """
    filename = file_storage.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported audio type. Use WAV or MP3 (FLAC, OGG, M4A, AAC, OPUS, WEBM also accepted).")

    t0 = time.time()
    tmp_path = _upload_to_temp(file_storage, "." + ext)
    try:
        if os.path.getsize(tmp_path) == 0:
            raise ValueError("The uploaded audio file is empty.")
        wav, sr = _decode(tmp_path)
        duration = float(wav.shape[-1]) / sr if sr else 0.0
        if duration < MIN_SECONDS:
            raise ValueError(f"Audio is too short ({duration:.1f} s). Please use at least {MIN_SECONDS:.0f} seconds of speech.")
        if float(wav.abs().max()) < 1e-4:
            raise ValueError("The audio appears to be silent.")

        # AASIST4 is required for a fused answer; if it cannot load this raises
        # AudioModelUnavailable and the route answers 503 rather than quietly
        # dropping to the models that failed on our clips.
        scorer = _aasist4()
        a4 = _score_one(scorer, tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    a4_fake = float(a4["p_fake"])
    a4_cut = aasist4_threshold(scorer)

    xlsr_fake = _score_xlsr(wav, sr)

    rf = {
        "verdict": "UNAVAILABLE",
        "fake_probability": None,
        "bonafide_score": None,
        "windows": 0,
        "reason": "Less than one second of speech is left after removing silence.",
    }
    try:
        rf_fake, windows = _score_rf(wav, sr)
    except AudioModelUnavailable:
        rf_fake, windows = None, 0
        rf["reason"] = "RandomForest model is not available."
    if rf_fake is not None:
        rf = {
            "verdict": "FAKE" if rf_fake >= THRESHOLD else "REAL",
            "fake_probability": round(rf_fake, 4),
            "bonafide_score": round(1.0 - rf_fake, 4),
            "windows": windows,
            "reason": None,
        }

    weights = fusion_weights()

    def lined_up(score, cut):
        """Move a model's own decision point to 0.5 so pooling is like for like."""
        if score is None:
            return None
        return _sigmoid(_logit(score) - _logit(cut))

    fused = fuse_fake_scores(
        {
            "aasist4": lined_up(a4_fake, a4_cut),
            "xlsr": lined_up(xlsr_fake, THRESHOLD),
            "rf": lined_up(rf_fake, THRESHOLD),
        },
        weights,
    )
    if fused is None:
        raise ValueError("No audio model produced a score for this clip.")

    return {
        "verdict": "FAKE" if fused >= THRESHOLD else "REAL",
        "fake_probability": round(fused, 4),
        "bonafide_score": round(1.0 - fused, 4),
        "threshold": THRESHOLD,
        "model_key": FUSED_KEY,
        "model": "Fused: AASIST4 + XLS-R + RandomForest",
        "analysed_seconds": round(min(duration, SEGMENT_SECONDS), 2),
        "duration_seconds": round(duration, 2),
        "weights": {name: weights.get(name, 1.0) for name in ("aasist4", "xlsr", "rf")},
        "models": {
            "aasist4": {
                "verdict": "FAKE" if a4_fake >= a4_cut else "REAL",
                "fake_probability": round(a4_fake, 4),
                "bonafide_score": round(1.0 - a4_fake, 4),
                "logit": round(float(a4["score"]), 4),
                "threshold": round(a4_cut, 4),
            },
            "xlsr": {
                "verdict": "FAKE" if xlsr_fake >= THRESHOLD else "REAL",
                "fake_probability": round(xlsr_fake, 4),
                "bonafide_score": round(1.0 - xlsr_fake, 4),
                "analysed_seconds": round(min(duration, SEGMENT_SECONDS), 2),
            },
            "rf": rf,
        },
        "seconds": round(time.time() - t0, 2),
    }


# --- AASIST4 ---------------------------------------------------------------
# Loaded once per process from tools/aasist4_score.py, so the download preflight,
# the five-file fetch and the logit handling live in one place. The file is found
# from this module's own location, never from the working directory.
# Reloading it per request costs about 13 seconds on CPU.

AASIST4_SCORER = Path(os.environ.get("AASIST4_SCORER", HERE / "tools" / "aasist4_score.py"))
# Optional: a local AASIST4 folder (skips the download) and where to put the download.
AASIST4_MODEL_PATH = os.environ.get("AASIST4_MODEL_PATH") or None
AASIST4_CACHE_DIR = os.environ.get("AASIST4_CACHE_DIR") or None


def _aasist4_class():
    """Import Aasist4 from tools/aasist4_score.py by file path.

    The path comes from this file's own location, not from the working directory, and
    the module is loaded from that exact file. A plain `import aasist4_score` would
    need tools/ on sys.path, which it is not when app.py runs from the repository root
    (tools/ is not a package), and it could pick up a different copy that happens to be
    installed. Loading by path also reports the real reason when the file is missing.
    """
    path = Path(AASIST4_SCORER).expanduser()
    if not path.is_file():
        raise AudioModelUnavailable(
            f"AASIST4 scorer not found at {path}. Copy aasist4_score.py into the "
            "repository's tools/ folder, or set AASIST4_SCORER to its path."
        )
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    module = sys.modules.get("aasist4_score")
    if module is None:
        spec = importlib.util.spec_from_file_location("aasist4_score", path)
        if spec is None or spec.loader is None:
            raise AudioModelUnavailable(f"Could not load the AASIST4 scorer from {path}.")
        module = importlib.util.module_from_spec(spec)
        sys.modules["aasist4_score"] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop("aasist4_score", None)
            raise AudioModelUnavailable(
                f"Could not import the AASIST4 scorer from {path}: {exc}"
            ) from exc
    scorer = getattr(module, "Aasist4", None)
    if scorer is None:
        raise AudioModelUnavailable(f"{path} does not define Aasist4.")
    return scorer


def _aasist4():
    """The AASIST4 scorer, loaded on first use and reused after that.

    Calls the class the way tools/aasist4_score.py documents it:
    Aasist4(model_path=None, device="cpu", window="start", invert=False, cache_dir=None),
    then scorer.score_files(paths, batch_size=4) returning a list of
    {"score": logit, "p_fake": probability, "label": "bonafide"|"spoof"}.
    """
    with _load_lock:
        if _state["aasist4"] is None:
            Aasist4 = _aasist4_class()
            if not hasattr(Aasist4, "score_files"):
                raise AudioModelUnavailable(
                    f"{AASIST4_SCORER} defines Aasist4 but it has no score_files() method, so it "
                    "is not the scorer this app expects. Replace it with the aasist4_score.py "
                    "from tools/ in the repository."
                )
            options = {"window": "start"}
            if AASIST4_MODEL_PATH:
                options["model_path"] = AASIST4_MODEL_PATH
            if AASIST4_CACHE_DIR:
                options["cache_dir"] = AASIST4_CACHE_DIR
            try:
                _state["aasist4"] = Aasist4(**options)
            except AudioModelUnavailable:
                raise
            except TypeError as exc:
                raise AudioModelUnavailable(
                    f"Aasist4(...) in {AASIST4_SCORER} rejected the arguments this app passes "
                    f"({', '.join(sorted(options))}): {exc}"
                ) from exc
            except Exception as exc:  # aasist4_score.Unavailable carries its own message
                raise AudioModelUnavailable(str(exc)) from exc
        return _state["aasist4"]


def _score_one(scorer, path):
    """Score one file with the AASIST4 scorer and return its score dict.

    One place for the call, so both AASIST4 paths use the documented API and a
    mismatched scorer reports what it returned instead of failing with a 500.
    """
    try:
        results = scorer.score_files([str(path)])
    except AudioModelUnavailable:
        raise
    except Exception as exc:
        raise AudioModelUnavailable(str(exc)) from exc
    if not results:
        raise AudioModelUnavailable(f"AASIST4 returned no score for {Path(path).name}.")
    result = results[0]
    if not isinstance(result, dict) or "score" not in result or "p_fake" not in result:
        raise AudioModelUnavailable(
            f"{AASIST4_SCORER.name} returned {type(result).__name__} from score_files(); this app "
            "expects a dict with 'score' and 'p_fake'."
        )
    return result


def aasist4_threshold(scorer):
    """AASIST4's own decision point, expressed as a fake probability."""
    return _sigmoid(-float(getattr(scorer, "threshold", -0.8046875)))


def _upload_to_temp(file_storage, suffix):
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as out:
        shutil.copyfileobj(file_storage.stream, out)
    return Path(tmp_path)


def analyse_audio_aasist4(file_storage):
    """Score the clip with AASIST4 alone, at AASIST4's own threshold.

    Same response fields as analyse_audio, plus the raw logit and the
    probability cut that belongs to this model (about 0.691, not 0.5).
    """
    filename = file_storage.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported audio type. Use WAV or MP3 (FLAC, OGG, M4A, AAC, OPUS, WEBM also accepted).")

    t0 = time.time()
    tmp_path = _upload_to_temp(file_storage, "." + ext)
    try:
        if os.path.getsize(tmp_path) == 0:
            raise ValueError("The uploaded audio file is empty.")
        wav, sr = _decode(tmp_path)
        duration = float(wav.shape[-1]) / sr if sr else 0.0
        if duration < MIN_SECONDS:
            raise ValueError(f"Audio is too short ({duration:.1f} s). Please use at least {MIN_SECONDS:.0f} seconds of speech.")
        if float(wav.abs().max()) < 1e-4:
            raise ValueError("The audio appears to be silent.")

        scorer = _aasist4()
        result = _score_one(scorer, tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    fake = float(result["p_fake"])
    cut = aasist4_threshold(scorer)
    return {
        "verdict": "FAKE" if fake >= cut else "REAL",
        "fake_probability": round(fake, 4),
        "bonafide_score": round(1.0 - fake, 4),
        "threshold": round(cut, 4),
        "logit": round(float(result["score"]), 4),
        "logit_threshold": round(float(getattr(scorer, "threshold", -0.8046875)), 4),
        "model_key": AASIST4_KEY,
        "model": AASIST4_MODEL,
        "analysed_seconds": round(min(duration, 4.04), 2),
        "duration_seconds": round(duration, 2),
        "seconds": round(time.time() - t0, 2),
    }
