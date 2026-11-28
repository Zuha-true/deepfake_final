"""Audio deepfake inference using the exported RandomForest model."""
import subprocess
import tempfile
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model" / "audio_rf.joblib"
rf, FEATURES = joblib.load(MODEL_PATH)
SAMPLE_RATE = 22050
WINDOW_SIZE = SAMPLE_RATE


def _window_features(y):
    """Return the 26 window means in the model's named feature schema."""
    features = {
        "chroma_stft": float(np.mean(librosa.feature.chroma_stft(y=y, sr=SAMPLE_RATE))),
        "rms": float(np.mean(librosa.feature.rms(y=y))),
        "spectral_centroid": float(np.mean(librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE))),
        "spectral_bandwidth": float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=SAMPLE_RATE))),
        "rolloff": float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=SAMPLE_RATE))),
        "zero_crossing_rate": float(np.mean(librosa.feature.zero_crossing_rate(y=y))),
    }
    mfcc = librosa.feature.mfcc(y=y, sr=SAMPLE_RATE, n_mfcc=20)
    features.update({f"mfcc{i + 1}": float(np.mean(mfcc[i])) for i in range(20)})
    return [features[name] for name in FEATURES]


def analyse_audio(file_storage):
    """Convert an uploaded audio clip and return its aggregate window prediction."""
    suffix = Path(file_storage.filename or "audio").suffix or ".audio"
    input_path = output_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as source:
            input_path = Path(source.name)
            file_storage.save(source)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as converted:
            output_path = Path(converted.name)

        try:
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", str(input_path),
                 "-ar", str(SAMPLE_RATE), "-ac", "1", str(output_path)],
                check=True, capture_output=True, text=True,
            )
        except FileNotFoundError as exc:
            raise ValueError("Audio conversion requires ffmpeg. Install it with `brew install ffmpeg`.") from exc
        except subprocess.CalledProcessError as exc:
            detail = (exc.stderr or "").strip()
            raise ValueError("Could not convert this audio file." + (f" {detail}" if detail else "")) from exc

        y, _ = librosa.load(str(output_path), sr=SAMPLE_RATE, mono=True)
        y, _ = librosa.effects.trim(y, top_db=25)
        count = len(y) // WINDOW_SIZE
        if count == 0:
            raise ValueError("Audio is too short after trimming. Please use at least 3 seconds of speech.")

        rows = [_window_features(y[i * WINDOW_SIZE:(i + 1) * WINDOW_SIZE]) for i in range(count)]
        windows = pd.DataFrame(rows, columns=FEATURES, dtype=np.float64)
        p_real = float(np.mean(rf.predict_proba(windows)[:, 1]))
        return {
            "label": "REAL" if p_real >= 0.5 else "FAKE",
            "confidence": round(max(p_real, 1 - p_real), 3),
            "real_probability": round(p_real, 3),
            "windows_analysed": count,
        }
    finally:
        for path in (input_path, output_path):
            if path is not None:
                path.unlink(missing_ok=True)
