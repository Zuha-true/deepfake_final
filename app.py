"""Deepfake image analysis: local research demo (Flask).

Run:  python app.py        then open http://127.0.0.1:5002
"""
import io
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image

import core
from audio_detector import analyse_audio

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE / "model"))
PORT = int(os.environ.get("PORT", "5002"))
MAX_BYTES = 20 * 1024 * 1024
ALLOWED = {"jpg", "jpeg", "png", "webp", "bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES

_lock = threading.Lock()
_state = {"detector": None, "baselines": {}}


def get_detector():
    with _lock:
        if _state["detector"] is None:
            if not (MODEL_DIR / "detector_config.json").exists():
                raise FileNotFoundError(
                    f"No exported model in {MODEL_DIR}. Copy detector_config.json and clip_lr.npz "
                    "from Google Drive (MyDrive/deepfake/model) into the model/ folder.")
            _state["detector"] = core.Detector(MODEL_DIR)
        return _state["detector"]


def get_baseline(hf_id):
    with _lock:
        if hf_id not in _state["baselines"]:
            _state["baselines"][hf_id] = core.Baseline(hf_id)
        return _state["baselines"][hf_id]


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


@app.get("/")
def index():
    cfg = {}
    try:
        det = get_detector()
        cfg = {"threshold": det.threshold, "band": det.band, "model": det.name, "ready": True}
    except Exception as e:  # show a helpful message in the page instead of crashing
        cfg = {"ready": False, "error": str(e), "threshold": 0.5, "band": 0.10, "model": ""}
    return render_template("index.html", cfg=cfg, baselines=core.BASELINES)


@app.post("/api/analyse")
def analyse():
    t0 = time.time()
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="Choose an image first."), 400
    ext = f.filename.rsplit(".", 1)[-1].lower() if "." in f.filename else ""
    if ext not in ALLOWED:
        return jsonify(error=f"Unsupported file type .{ext}. Use JPG, PNG, WEBP or BMP."), 400
    try:
        raw = f.read()  # processed in memory; nothing is written to disk
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        return jsonify(error="This file could not be read as an image."), 400
    if img.width * img.height > 20_000_000:
        return jsonify(error="Image is larger than 20 megapixels."), 400

    try:
        det = get_detector()
    except Exception as e:
        return jsonify(error=str(e)), 500

    try:
        band = _clamp(float(request.form.get("band", det.band)), 0.0, 0.30)
    except ValueError:
        band = det.band
    compare = request.form.get("compare") == "on"

    img512 = core.preprocess_512(img)
    p = float(det.predict_proba([img512])[0])
    verdict = core.decide(p, det.threshold, band)
    result = {
        "report_id": str(uuid.uuid4()),
        "model": {
            "name": det.name, "prob_fake": p, "verdict": verdict,
            "threshold": det.threshold, "band": band,
            "uncertain_low": max(0.0, det.threshold - band),
            "uncertain_high": min(1.0, det.threshold + band),
        },
        "baselines": [],
    }

    if compare:
        for hf_id, label in core.BASELINES.items():
            try:
                bp = float(get_baseline(hf_id).prob_fake([img512])[0])
                # Baselines are plain classifiers: they have no tuned threshold or band.
                result["baselines"].append({"name": label, "prob_fake": bp,
                                            "verdict": "FAKE" if bp >= 0.5 else "REAL"})
            except Exception as e:
                result["baselines"].append({"name": label, "error": str(e)[:200]})

    result["seconds"] = round(time.time() - t0, 2)
    return jsonify(result)


@app.post("/api/analyse_audio")
def analyse_audio_route():
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify(error="Choose an audio file first."), 400
    try:
        return jsonify(analyse_audio(f))
    except ValueError as e:
        return jsonify(error=str(e)), 400


if __name__ == "__main__":
    print(f"Model folder: {MODEL_DIR}")
    if shutil.which("ffmpeg") is None:
        print("WARNING: ffmpeg was not found. Install it with `brew install ffmpeg` for audio detection.")
    print(f"Open http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=False)
