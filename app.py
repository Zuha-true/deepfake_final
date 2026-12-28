"""Deepfake image analysis: local research demo (Flask).

Run:  python app.py        then open http://127.0.0.1:5002
"""
import io
import logging
import os
import shutil
import threading
import time
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image

import core
import audio_detector

HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", HERE / "model"))
PORT = int(os.environ.get("PORT", "5002"))
MAX_BYTES = 20 * 1024 * 1024
ALLOWED = {"jpg", "jpeg", "png", "webp", "bmp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES
app.jinja_env.auto_reload = True  # pick up template edits without restarting the server


@app.context_processor
def _static_versioning():
    """static_url('audio.js') -> /static/audio.js?v=<mtime>, so browsers never run a stale cached copy."""
    def static_url(filename):
        try:
            version = int((HERE / "static" / filename).stat().st_mtime)
        except OSError:
            version = 0
        return url_for("static", filename=filename, v=version)
    return {"static_url": static_url}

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


@app.before_request
def check_origin():
    """Stop other websites from posting to this local server."""
    origin = request.headers.get("Origin")
    own = {f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"}
    if origin and origin not in own and not origin.startswith("chrome-extension://"):
        return jsonify(error="Origin not allowed."), 403


@app.get("/api/health")
def health():
    # Read only: never triggers or waits for a model load.
    return jsonify(ok=True,
                   image_ready=_state["detector"] is not None,
                   audio_ready=audio_detector._state["aasist4"] is not None)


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
        return jsonify(audio_detector.analyse_audio_aasist4(f))
    except ValueError as e:  # invalid, corrupted, too short or silent audio: safe to show
        return jsonify(error=str(e)), 400
    except audio_detector.AudioModelUnavailable:
        app.logger.exception("Audio model unavailable")
        return jsonify(error="The audio model is not available on the server. Check the server log."), 503
    except Exception:
        app.logger.exception("Audio analysis failed")
        return jsonify(error="Audio analysis failed. Please try another file."), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File is larger than 20 MiB."), 413


def _preload_models():
    """Load both models once, one after the other, so they stay in memory for every request.

    Library imports happen here in the main thread first: transformers loads its classes lazily,
    and importing it from two threads at once (page load + audio preload) can fail.
    """
    print("Loading libraries...")
    from transformers import AutoImageProcessor, AutoModelForImageClassification, CLIPModel  # noqa: F401

    def _run():
        for name, load in (("Image", get_detector), ("Audio (AASIST4)", audio_detector.preload)):
            try:
                load()
                print(f"{name} model ready.")
            except Exception:
                app.logger.exception("%s model preload failed", name)

    threading.Thread(target=_run, name="model-preload", daemon=True).start()


if __name__ == "__main__":
    print(f"Model folder: {MODEL_DIR}")
    logging.basicConfig(level=logging.INFO)
    if shutil.which("ffmpeg") is None:
        print("Note: ffmpeg not found. Audio mode reads WAV, MP3, FLAC and OGG; install ffmpeg for M4A/AAC/WEBM.")
    if os.environ.get("AUDIO_PRELOAD", "1") != "0":
        _preload_models()
    print(f"Open http://127.0.0.1:{PORT}")
    app.run(host="127.0.0.1", port=PORT, debug=False)

