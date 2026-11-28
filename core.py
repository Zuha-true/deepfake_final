"""Shared image pipeline + inference core.

This is the SAME code as section 0.3 of the Colab notebook, so the app runs exactly
what was evaluated in Colab. Do not change the preprocessing without re-evaluating.
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

PROC_SIZE = 512   # shorter side -> 512, centre-crop 512x512
NET_SIZE = 224    # network input size
JPEG_Q = 95       # every image goes through one JPEG q95 save
CLIP_NAME = "openai/clip-vit-large-patch14"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
LABELS = {0: "real", 1: "fake"}


def preprocess_512(img):
    """EXIF fix -> RGB (alpha on white) -> shorter side 512 (Lanczos) -> centre-crop -> JPEG q95 round trip."""
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    img = img.convert("RGB")
    w, h = img.size
    s = PROC_SIZE / min(w, h)
    nw, nh = max(PROC_SIZE, int(round(w * s))), max(PROC_SIZE, int(round(h * s)))
    img = img.resize((nw, nh), Image.LANCZOS)
    left, top = (nw - PROC_SIZE) // 2, (nh - PROC_SIZE) // 2
    img = img.crop((left, top, left + PROC_SIZE, top + PROC_SIZE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=JPEG_Q)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert("RGB")


def resize_net(img512):
    return img512.resize((NET_SIZE, NET_SIZE), Image.BICUBIC)


def five_crops(img512):
    o = PROC_SIZE - NET_SIZE
    c = o // 2
    return [img512.crop((x, y, x + NET_SIZE, y + NET_SIZE)) for x, y in [(0, 0), (o, 0), (0, o), (o, o), (c, c)]]


def crops_for(img512, pipeline):
    return [resize_net(img512)] if pipeline == "resize" else five_crops(img512)


def pil_to_array(img, mean, std):
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    a = (a - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


def _amp(device):
    import torch
    is_cuda = str(device).startswith("cuda")
    return torch.autocast(device_type="cuda" if is_cuda else "cpu", dtype=torch.float16, enabled=is_cuda)


def _batched(imgs, mean, std, fn, bs):
    outs = []
    for i in range(0, len(imgs), bs):
        arr = np.stack([pil_to_array(im, mean, std) for im in imgs[i:i + bs]])
        outs.append(fn(arr))
    return np.concatenate(outs, axis=0)


def clip_embed(clip, x):
    vo = clip.vision_model(pixel_values=x)
    e = clip.visual_projection(vo.pooler_output)
    return e / e.norm(dim=-1, keepdim=True)


def clip_features(clip, imgs224, device, bs=32):
    import torch

    def f(arr):
        x = torch.from_numpy(arr).to(device)
        with torch.no_grad(), _amp(device):
            e = clip_embed(clip, x)
        return e.float().cpu().numpy()

    return _batched(imgs224, CLIP_MEAN, CLIP_STD, f, bs)


def probs_hf(net, imgs512, pipeline, mean, std, device, bs=32):
    import torch
    was_training = net.training
    net.eval()
    crops = [c for im in imgs512 for c in crops_for(im, pipeline)]

    def f(arr):
        x = torch.from_numpy(arr).to(device)
        with torch.no_grad(), _amp(device):
            logits = net(pixel_values=x).logits
        return torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()

    p = _batched(crops, mean, std, f, bs)
    net.train(was_training)
    return p.reshape(len(imgs512), -1).mean(axis=1)


def probs_clip_lr(clip, lr, imgs512, pipeline, device, bs=32):
    crops = [c for im in imgs512 for c in crops_for(im, pipeline)]
    feats = clip_features(clip, crops, device, bs)
    z = (feats - lr["mean"]) / lr["scale"]
    p = 1.0 / (1.0 + np.exp(-(z @ lr["coef"] + lr["intercept"])))
    return p.reshape(len(imgs512), -1).mean(axis=1)


def decide(p, threshold, band):
    """FAKE / REAL / UNCERTAIN. UNCERTAIN band is threshold +- band."""
    if p >= threshold + band:
        return "FAKE"
    if p <= threshold - band:
        return "REAL"
    return "UNCERTAIN"


class Detector:
    """Loads an exported model folder (detector_config.json + weights) and predicts P(fake)."""

    def __init__(self, model_dir, device=None):
        import torch
        self.dir = Path(model_dir)
        with open(self.dir / "detector_config.json") as f:
            self.cfg = json.load(f)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.kind = self.cfg["kind"]
        self.pipeline = self.cfg["pipeline"]
        self.threshold = float(self.cfg["threshold"])
        self.band = float(self.cfg["band"])
        self.name = self.cfg["display_name"]
        self.mean, self.std = tuple(self.cfg["mean"]), tuple(self.cfg["std"])
        if self.kind == "clip_lr":
            from transformers import CLIPModel
            self.clip = CLIPModel.from_pretrained(self.cfg["clip_name"]).float().to(self.device).eval()
            z = np.load(self.dir / "clip_lr.npz")
            self.lr = {"mean": z["mean"], "scale": z["scale"], "coef": z["coef"], "intercept": float(z["intercept"])}
        elif self.kind == "hf":
            from transformers import AutoModelForImageClassification
            self.net = AutoModelForImageClassification.from_pretrained(str(self.dir)).float().to(self.device).eval()
        else:
            raise ValueError("unknown model kind: %r" % self.kind)

    def predict_proba(self, imgs512):
        if self.kind == "clip_lr":
            return probs_clip_lr(self.clip, self.lr, imgs512, self.pipeline, self.device)
        return probs_hf(self.net, imgs512, self.pipeline, self.mean, self.std, self.device)


# The two existing open-source detectors we compare against.
BASELINES = {
    "prithivMLmods/Deep-Fake-Detector-v2-Model": "Deep-Fake-Detector-v2 (prithivMLmods)",
    "dima806/deepfake_vs_real_image_detection": "deepfake_vs_real_image_detection (dima806)",
}


class Baseline:
    def __init__(self, hf_id, device=None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification
        self.hf_id = hf_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(hf_id)
        self.net = AutoModelForImageClassification.from_pretrained(hf_id).float().to(self.device).eval()
        id2label = {int(k): str(v) for k, v in self.net.config.id2label.items()}
        fake = [k for k, v in id2label.items() if "fake" in v.lower()]
        if len(fake) != 1:
            raise ValueError("cannot tell which label means fake in %s" % id2label)
        self.fake_idx = fake[0]
        self.id2label = id2label

    def prob_fake(self, imgs, bs=16):
        import torch
        out = []
        for i in range(0, len(imgs), bs):
            batch = [im.convert("RGB") for im in imgs[i:i + bs]]
            inputs = self.proc(images=batch, return_tensors="pt")
            x = inputs["pixel_values"].to(self.device)
            with torch.no_grad(), _amp(self.device):
                logits = self.net(pixel_values=x).logits
            out.append(torch.softmax(logits.float(), dim=-1)[:, self.fake_idx].cpu().numpy())
        return np.concatenate(out)
