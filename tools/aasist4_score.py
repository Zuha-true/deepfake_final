"""Score audio with AASIST4, a speech deepfake detector built for modern TTS.

Additive only: this file changes nothing else in the repository.

AASIST4 is lab260/AASIST4: a W2V-BERT 2.0 front end with an 8-branch AASIST
back end, 581M parameters (2.3 GB fp32), trained on 26k hours from 42 corpora
in 40+ languages. Number 1 on the Speech Anti-Spoofing Arena, pooled EER
4.05% over 15 test sets and 0.98% on In-the-Wild. Licence CC BY-NC 4.0, so
non-commercial use only.

Install once, inside the repository's virtualenv:

    pip install torch torchaudio "transformers>=4.38" huggingface_hub safetensors soundfile numpy

First use downloads 2.33 GB - model.safetensors plus config.json,
preprocessor_config.json, model.py and inference.py - into the Hugging Face
cache (~/.cache/huggingface/hub/models--lab260--AASIST4). It deliberately skips
the repository's second copy of the same weights in onnx/ and its evaluation
scores, which would take the download to 5.3 GB. After that it runs offline
from the cache. If free disk is under 3.33 GB (the download plus headroom) the
script stops before downloading and says how much is free.

One clip:

    python tools/aasist4_score.py --file ~/Downloads/clip.wav

Prove the direction on one clip you know is real and one you know is fake,
before trusting any number it prints:

    python tools/aasist4_score.py --check ~/clips/genuine.wav ~/clips/elevenlabs.wav

A folder:

    python tools/aasist4_score.py --folder ~/clips/fake --limit 20 --out scores.csv

Reading the score: AASIST4 returns a bona fide logit, so HIGHER means more
likely genuine. The model's own equal-error-rate threshold is about -0.805
(model.threshold), which is where its "bonafide" and "spoof" labels switch.
This script reports that logit, a fake probability of sigmoid(-score), and the
verdict at the model's own threshold. The equivalent probability cut is
sigmoid(-threshold), about 0.69, NOT 0.5, so do not read 0.5 as the model's
decision point.

Speed: one window is about 4.04 s of audio; the model reads the first window by
default, or averages overlapping windows with --window all. On a Mac CPU expect
a few seconds per window; the script prints the measured seconds per clip.
"""

import argparse
import csv
import importlib.util
import math
import os
import shutil
import sys
import time
from pathlib import Path

MODEL_ID = "lab260/AASIST4"

# Only what inference needs. The repository also ships a second copy of the same
# weights as onnx/aasist4.onnx.data plus 160 files of evaluation scores; pulling
# the whole repo costs 5.3 GB instead of 2.33 GB.
ALLOW_PATTERNS = [
    "model.safetensors",
    "config.json",
    "preprocessor_config.json",
    "model.py",
    "inference.py",
]
DOWNLOAD_BYTES = 2_325_915_548  # those five files, measured on the Hub
MARGIN_BYTES = 1_000_000_000  # room for the cache overhead and her own work
AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm",
}
INSTALL = (
    'pip install torch torchaudio "transformers>=4.38" huggingface_hub '
    "safetensors soundfile numpy"
)


def human(size):
    """Decimal units, so the number matches what the model card and Finder say."""
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if size < 1000 or unit == "TB":
            return "%d bytes" % size if unit == "bytes" else "%.2f %s" % (size, unit)
        size /= 1000.0


def cache_root(explicit=None):
    """Where the weights land: --cache-dir, else HF_HOME, else the HF default."""
    if explicit:
        return Path(explicit).expanduser()
    home = os.environ.get("HF_HOME")
    if home:
        return Path(home).expanduser() / "hub"
    try:
        from huggingface_hub import constants

        return Path(constants.HF_HUB_CACHE)
    except Exception:
        return Path.home() / ".cache" / "huggingface" / "hub"


def existing_parent(path):
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return probe


def preflight(cache, required=None):
    """Stop before downloading if the disk cannot hold it. Raises Unavailable."""
    required = DOWNLOAD_BYTES + MARGIN_BYTES if required is None else required
    probe = existing_parent(cache)
    try:
        free = shutil.disk_usage(probe).free
    except OSError:
        return  # cannot tell; let the download report its own error
    if free >= required:
        return
    raise Unavailable(
        "not enough disk space for AASIST4, so nothing was downloaded.\n"
        "  needs: %s download plus %s headroom = %s\n"
        "  free at %s: %s\n"
        "Free some space, or put the cache on another disk:\n"
        "  HF_HOME=/Volumes/YourDisk/huggingface python tools/aasist4_score.py --file clip.wav\n"
        "Or point at a copy you already have:\n"
        "  python tools/aasist4_score.py --file clip.wav --model-path /path/to/AASIST4\n"
        "If an earlier attempt left a partial download, this removes it and reclaims the "
        "space (it may hold a 2.33 GB onnx copy that inference never uses):\n"
        "  rm -rf \"%s\""
        % (
            human(DOWNLOAD_BYTES),
            human(MARGIN_BYTES),
            human(required),
            probe,
            human(free),
            Path(cache) / "models--lab260--AASIST4",
        )
    )


class Unavailable(RuntimeError):
    """AASIST4 cannot be loaded. The message says what to do about it."""


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def fake_probability(score, invert=False):
    """AASIST4 scores a bona fide logit: higher means human, so fake is sigmoid(-score)."""
    return sigmoid(score) if invert else sigmoid(-score)


SNAPSHOT_MODULE = "_aasist4_snapshot_model"


def _snapshot_model(path):
    """Import <path>/model.py by file path under a private module name.

    The snapshot ships its model as model.py, the same bare name as the repository's
    audio_model/model.py. A plain `from model import AASIST4` therefore returns whichever
    file is already cached under "model" in sys.modules, which inside the Flask app is the
    repository's XLS-R model, and the import fails with "cannot import name 'AASIST4' from
    'model'". Loading the snapshot's own file by path, under a name of its own, avoids the
    clash and does not depend on sys.path order.
    """
    module_file = Path(path) / "model.py"
    if not module_file.is_file():
        raise Unavailable(
            "no model.py in %s, so the AASIST4 code is missing.\nDelete %s and run again."
            % (path, path)
        )
    cached = sys.modules.get(SNAPSHOT_MODULE)
    if cached is not None and getattr(cached, "__file__", None) == str(module_file):
        model_class = getattr(cached, "AASIST4", None)
        if model_class is not None:
            return model_class
    spec = importlib.util.spec_from_file_location(SNAPSHOT_MODULE, module_file)
    if spec is None or spec.loader is None:
        raise Unavailable("could not load the AASIST4 code from %s." % module_file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[SNAPSHOT_MODULE] = module
    try:
        spec.loader.exec_module(module)
    except Exception as error:
        sys.modules.pop(SNAPSHOT_MODULE, None)
        raise Unavailable(
            "could not import the AASIST4 model code from %s (%s).\nIf the download was "
            "interrupted, delete %s and run again." % (path, error, path)
        ) from error
    model_class = getattr(module, "AASIST4", None)
    if model_class is None:
        raise Unavailable("%s does not define AASIST4." % module_file)
    return model_class


class Aasist4:
    """Thin wrapper so one download serves both this script and the evaluator."""

    def __init__(self, model_path=None, device="cpu", window="start", invert=False, cache_dir=None):
        self.window = window
        self.invert = invert
        self.device = device
        try:
            import torch  # noqa: F401
        except ModuleNotFoundError as error:
            raise Unavailable(
                "PyTorch is not installed in this environment (%s).\nInstall it with:\n  %s"
                % (error.name, INSTALL)
            ) from error

        path = Path(model_path).expanduser() if model_path else self._download(cache_dir)
        if not path.is_dir():
            raise Unavailable(
                "no AASIST4 folder at %s. Run without --model-path to download it, or point "
                "--model-path at a folder holding model.py and model.safetensors." % path
            )
        # Keep the snapshot folder importable for anything model.py may pull in by a
        # bare name, but load model.py itself by path: see _snapshot_model().
        sys.path.insert(0, str(path))
        AASIST4 = _snapshot_model(path)

        try:
            self.model = AASIST4.from_pretrained(str(path)).eval().to(device)
        except Exception as error:
            raise Unavailable(
                "the AASIST4 weights did not load (%s).\nIf the download was interrupted, "
                "delete %s and run again." % (str(error)[:200], path)
            ) from error
        self.threshold = float(getattr(self.model, "threshold", -0.8046875))

    @staticmethod
    def _download(cache_dir=None):
        try:
            from huggingface_hub import snapshot_download
        except ModuleNotFoundError as error:
            raise Unavailable(
                "huggingface_hub is not installed (%s).\nInstall it with:\n  %s"
                % (error.name, INSTALL)
            ) from error
        cache = cache_root(cache_dir)
        preflight(cache)  # before the print, so a refusal reads as a refusal
        print(
            "downloading %s: %s of weights plus five small files, once, into %s"
            % (MODEL_ID, human(DOWNLOAD_BYTES), cache),
            file=sys.stderr,
        )
        try:
            return Path(
                snapshot_download(
                    MODEL_ID,
                    allow_patterns=ALLOW_PATTERNS,
                    cache_dir=str(cache) if cache_dir else None,
                )
            )
        except Exception as error:
            raise Unavailable(
                "could not download %s (%s).\nThe cache is at %s; if the download was "
                "interrupted, delete %s and run again, or pass --model-path."
                % (MODEL_ID, str(error)[:200], cache, cache / "models--lab260--AASIST4")
            ) from error

    def score_files(self, paths, batch_size=4):
        """Return [{'score', 'p_fake', 'label'}] in the same order as paths."""
        paths = [str(path) for path in paths]
        try:
            scores = self.model.score(
                paths, window=self.window, batch_size=batch_size
            )
        except Exception as error:
            raise Unavailable(
                "AASIST4 could not score these files (%s)." % str(error)[:200]
            ) from error
        out = []
        for score in scores:
            score = float(score)
            out.append(
                {
                    "score": score,
                    "p_fake": fake_probability(score, self.invert),
                    "label": "bonafide" if score >= self.threshold else "spoof",
                }
            )
        return out


def report(path, result, threshold):
    print(
        "  %-40s logit %7.3f  fake %.4f  %s"
        % (Path(path).name[:40], result["score"], result["p_fake"], result["label"].upper())
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="one audio file to score")
    parser.add_argument("--folder", help="score every audio file in this folder")
    parser.add_argument("--limit", type=int, default=0, help="stop after N files in --folder")
    parser.add_argument("--check", nargs=2, metavar=("REAL", "FAKE"),
                        help="prove the direction on one known-real and one known-fake clip")
    parser.add_argument("--window", choices=["start", "all"], default="start",
                        help="first 4 s window, or average over the whole recording")
    parser.add_argument("--model-path", help="local AASIST4 folder instead of downloading")
    parser.add_argument("--cache-dir", help="where to put the 2.33 GB download (default: the Hugging Face cache)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--invert", action="store_true",
                        help="only if --check shows the direction is the other way round")
    parser.add_argument("--out", help="write path, logit, fake probability and label as CSV")
    args = parser.parse_args()

    if not (args.file or args.folder or args.check):
        parser.error("give --file, --folder or --check")

    started = time.time()
    try:
        scorer = Aasist4(
            model_path=args.model_path,
            device=args.device,
            window=args.window,
            invert=args.invert,
            cache_dir=args.cache_dir,
        )
    except Unavailable as error:
        print("AASIST4 is not available:\n  %s" % error, file=sys.stderr)
        return 2
    loaded = time.time() - started
    print(
        "AASIST4 ready in %.1f s on %s; its own threshold is %.4f (fake probability cut %.3f)"
        % (loaded, args.device, scorer.threshold, fake_probability(scorer.threshold, args.invert))
    )

    if args.check:
        real, fake = args.check
        started = time.time()
        results = scorer.score_files([real, fake])
        elapsed = time.time() - started
        print("\ndirection check, %d clips in %.1f s (%.1f s/clip):" % (2, elapsed, elapsed / 2))
        for path, result in zip((real, fake), results):
            report(path, result, scorer.threshold)
        real_p, fake_p = results[0]["p_fake"], results[1]["p_fake"]
        print()
        if real_p < fake_p:
            print("  direction looks right: the known-real clip has the lower fake probability.")
            print("  margins: real %.4f, fake %.4f" % (real_p, fake_p))
            return 0
        print("  direction looks WRONG: the known-real clip has the higher fake probability.")
        print("  rerun with --invert and check that it flips, then report it.")
        return 1

    paths = []
    if args.file:
        paths.append(Path(args.file))
    if args.folder:
        paths += sorted(
            path for path in Path(args.folder).rglob("*")
            if path.suffix.lower() in AUDIO_EXTENSIONS
        )
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print("no audio files found", file=sys.stderr)
        return 2

    started = time.time()
    try:
        results = scorer.score_files(paths)
    except Unavailable as error:
        print("AASIST4 could not score these files:\n  %s" % error, file=sys.stderr)
        return 2
    elapsed = time.time() - started
    print("\n%d clip%s in %.1f s (%.2f s/clip):" % (len(paths), "" if len(paths) == 1 else "s", elapsed, elapsed / len(paths)))
    for path, result in zip(paths, results):
        report(path, result, scorer.threshold)

    if args.out:
        with open(args.out, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "logit", "fake_probability", "label"])
            for path, result in zip(paths, results):
                writer.writerow(
                    [path, "%.4f" % result["score"], "%.4f" % result["p_fake"], result["label"]]
                )
        print("\nwritten to %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
