"""Audio deepfake detection with AASIST4 (lab260/AASIST4).

One model, one path. AASIST4 scores the clip and the app reports its fake probability
against AASIST4's own decision point, a fake probability of 0.691 (the published logit
threshold is -0.8046875), not against a blanket 0.5.

The two earlier audio models (XLS-R and a RandomForest) and the fused answer they fed
were removed from this branch: neither separated real voices from modern generated
speech on our own clips, and combining them could not fix that. The history is in
docs/APPROACH.md; the code is kept on the audio-ensemble-aasist4 branch.
"""
import array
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
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent

AASIST4_KEY = "aasist4"
AASIST4_MODEL = "lab260/AASIST4"
AASIST4_SCORER = Path(os.environ.get("AASIST4_SCORER", HERE / "tools" / "aasist4_score.py"))
# Optional: a local AASIST4 folder (skips the download) and where to put the download.
AASIST4_MODEL_PATH = os.environ.get("AASIST4_MODEL_PATH") or None
AASIST4_CACHE_DIR = os.environ.get("AASIST4_CACHE_DIR") or None

SAMPLE_RATE = 16000  # AASIST4's input rate
MIN_SECONDS = 3.0  # shorter clips are looped, so the model mostly hears repetition
WINDOW_SECONDS = 4.04  # 64,600 samples at 16 kHz, the window AASIST4 sees
TARGET_PEAK = 0.95  # the analysed window is scaled so its loudest sample sits here, of full scale
SILENCE_DB = -35.0  # a 20 ms frame this far below the loudest frame counts as silence
FRAME_MS = 20  # the frame the leading-silence scan measures

ALLOWED_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a", "aac", "opus", "webm", "mpeg"}


class AudioModelUnavailable(RuntimeError):
    """The model could not be loaded (missing files, packages or weights)."""


_load_lock = threading.Lock()
_state = {"aasist4": None}


# --- AASIST4 ---------------------------------------------------------------
# Loaded once per process from tools/aasist4_score.py, so the download preflight,
# the five-file fetch and the logit handling live in one place. The file is found
# from this module's own location, never from the working directory.
# Reloading it per request costs about 13 seconds on CPU.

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


def _cache_roots():
    """Hugging Face cache folders to look in, the most explicit first.

    Mirrors tools/aasist4_score.py so the app looks where the scorer would download to.
    """
    roots = []
    if AASIST4_CACHE_DIR:
        roots.append(Path(AASIST4_CACHE_DIR).expanduser())
    home = os.environ.get("HF_HOME")
    if home:
        roots.append(Path(home).expanduser() / "hub")
    try:
        from huggingface_hub import constants

        roots.append(Path(constants.HF_HUB_CACHE))
    except Exception:
        roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    unique, seen = [], set()
    for root in roots:
        if str(root) not in seen:
            seen.add(str(root))
            unique.append(root)
    return unique


def _cached_snapshot():
    """A complete AASIST4 snapshot already in the cache, or None.

    The scorer's disk preflight runs before it looks for a local copy, so on a nearly
    full disk an already downloaded model reads as missing. If the weights are here,
    hand the folder to Aasist4 as model_path: the download path, and its disk check,
    is then never entered.
    """
    for root in _cache_roots():
        snapshots = root / "models--lab260--AASIST4" / "snapshots"
        if not snapshots.is_dir():
            continue
        found = [
            folder for folder in snapshots.iterdir()
            if (folder / "model.safetensors").is_file() and (folder / "config.json").is_file()
        ]
        if not found:
            continue
        found.sort(key=lambda folder: (folder / "model.safetensors").stat().st_mtime, reverse=True)
        return found[0]
    return None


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
            else:
                cached = _cached_snapshot()
                if cached is not None:
                    options["model_path"] = str(cached)
                    logger.info("AASIST4: using the weights already in %s", cached)
                elif AASIST4_CACHE_DIR:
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

    One place for the call, so a scorer whose API does not match reports what it
    returned instead of failing later with a 500.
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


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def aasist4_threshold(scorer):
    """AASIST4's own decision point, expressed as a fake probability."""
    return _sigmoid(-float(getattr(scorer, "threshold", -0.8046875)))


def preload():
    """Load the model once, called from the app's preload thread."""
    _aasist4()


# --- one clip --------------------------------------------------------------

def _upload_to_temp(file_storage, suffix):
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as out:
        shutil.copyfileobj(file_storage.stream, out)
    return Path(tmp_path)


def _to_wav16k(source, target):
    """Convert any accepted format to mono 16 kHz 16-bit WAV with ffmpeg.

    AASIST4 wants mono 16 kHz audio. Converting here means every format the page
    accepts reaches the model in the same shape, and the duration and silence checks
    below can read a plain WAV without pulling in an audio library.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise ValueError("Audio conversion requires ffmpeg. Install it with `brew install ffmpeg`.")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(source), "-vn",
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", "-f", "wav", str(target)],
            check=True, capture_output=True, text=True, timeout=180,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or "").strip().splitlines()
        raise ValueError(
            "Could not convert this audio file." + (f" {detail[-1]}" if detail else "")
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Converting this audio file took too long. Try a shorter clip.") from exc


def _read_wav(path):
    """Every sample of a mono 16-bit WAV, its rate, and its duration in seconds."""
    with wave.open(str(path), "rb") as wav:
        rate = wav.getframerate() or SAMPLE_RATE
        frames = wav.getnframes()
        data = wav.readframes(frames)
    samples = array.array("h")
    samples.frombytes(data[: len(data) - (len(data) % 2)])
    return samples, rate, frames / float(rate)


def _peak(samples):
    """The loudest sample in an array, positive or negative, at C speed."""
    if not len(samples):
        return 0
    return max(max(samples), -min(samples))


def _speech_start(samples, rate):
    """Sample index where the leading silence ends, or None if there is no speech.

    The threshold is relative to the loudest 20 ms frame, 35 dB below it, so a quiet
    laptop microphone and a loud recording are judged the same way; an absolute floor
    of 3 counts keeps a clip of pure digital silence silent whatever its peak.
    """
    if not len(samples):
        return None
    frame = max(1, int(rate * FRAME_MS / 1000))
    peaks = [
        _peak(samples[start:start + frame])
        for start in range(0, len(samples), frame)
    ]
    if not peaks:
        return None
    loudest = max(peaks)
    if loudest < 3:
        return None
    threshold = max(3.0, loudest * (10.0 ** (SILENCE_DB / 20.0)))
    for index, value in enumerate(peaks):
        if value >= threshold:
            return index * frame
    return None


def _write_wav(path, samples, rate):
    """Write mono 16-bit samples to a WAV file."""
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.tobytes())


def _analysed_window(samples, rate):
    """The window the model will see, and how it was chosen.

    Leading silence is skipped so a recording that starts with room noise still begins
    at the speech, exactly as a file cut to the speech would. The window is then peak
    normalised, so a quiet microphone and a loud file reach the model at the same level;
    a file that is already at full scale is scaled by about 1.0.
    """
    start = _speech_start(samples, rate)
    if start is None:
        raise ValueError("The audio appears to be silent.")
    size = int(WINDOW_SECONDS * rate)
    window = samples[start:start + size]
    peak = _peak(window)
    gain = (TARGET_PEAK * 32767.0 / peak) if peak else 1.0
    if peak:
        window = array.array(
            "h", (max(-32768, min(32767, int(round(value * gain)))) for value in window)
        )
    return window, start, gain


def analyse_audio_aasist4(file_storage):
    """Score an uploaded clip with AASIST4, at AASIST4's own threshold.

    Raises ValueError for bad input and AudioModelUnavailable for model problems.
    """
    filename = file_storage.filename or ""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(
            "Unsupported audio type. Use WAV or MP3 (FLAC, OGG, M4A, AAC, OPUS, WEBM also accepted)."
        )

    t0 = time.time()
    upload_path = wav_path = window_path = None
    try:
        upload_path = _upload_to_temp(file_storage, "." + ext)
        if os.path.getsize(upload_path) == 0:
            raise ValueError("The uploaded audio file is empty.")
        fd, wav_name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        wav_path = Path(wav_name)
        _to_wav16k(upload_path, wav_path)

        samples, rate, duration = _read_wav(wav_path)
        if duration < MIN_SECONDS:
            raise ValueError(
                f"Audio is too short ({duration:.1f} s). Please use at least "
                f"{MIN_SECONDS:.0f} seconds of speech."
            )
        if _peak(samples) < 3:  # 16-bit samples; 3 is about -80 dBFS
            raise ValueError("The audio appears to be silent.")
        window, start, gain = _analysed_window(samples, rate)  # raises if silent after the skip

        fd, window_name = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        window_path = Path(window_name)
        _write_wav(window_path, window, rate)

        scorer = _aasist4()
        result = _score_one(scorer, window_path)
    finally:
        for path in (upload_path, wav_path, window_path):
            if path is not None:
                Path(path).unlink(missing_ok=True)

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
        "analysed_seconds": round(len(window) / float(rate), 2),
        "duration_seconds": round(duration, 2),
        "start_seconds": round(start / float(rate), 3),
        "gain": round(gain, 3),
        "seconds": round(time.time() - t0, 2),
    }
