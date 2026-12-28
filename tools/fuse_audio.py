"""Fuse the two audio models that already live in this repository.

Additive only: this file changes nothing else. Run it from the repository root.

One clip:

    python tools/fuse_audio.py --file ~/Downloads/clip.wav

A labelled folder each, to see which model catches what on your own clips:

    python tools/fuse_audio.py --real ~/clips/real --fake ~/clips/fake

Both models are called in-process through audio_detector, so no server needs
to be running. XLS-R and the RandomForest are scored separately, then their
fake scores are pooled in log-odds.

Averaging raw scores is the trap: 0.05 and 0.95 average to a useless 0.5, the
same number as two models that agree at 0.5. Log-odds let them cancel, which
is the honest reading of a disagreement.

Requires the feature/audio-ensemble branch, where audio_detector.analyse_audio
takes a model argument and both models exist. On main only the RandomForest is
present, and the script says so instead of scoring the same model twice.

Weights default to 2 for XLS-R and 1 for the RandomForest. That is a starting
prior, not a measurement. Run the labelled mode on your own clips and set the
weights to what the counts show.

Neither score is a calibrated probability and the two are not the same kind of
number. The fused score is a decision aid.
"""

import argparse
import inspect
import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm", ".mpeg",
}
THRESHOLDS = {"fake_at_or_above": 0.65, "authentic_at_or_below": 0.35}
EPSILON = 1e-6


def logit(p):
    p = min(max(float(p), EPSILON), 1.0 - EPSILON)
    return math.log(p / (1.0 - p))


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def decide(score, thresholds=None):
    if score is None:
        return "inconclusive"
    limits = dict(THRESHOLDS)
    limits.update(thresholds or {})
    if score >= limits["fake_at_or_above"]:
        return "suspicious"
    if score <= limits["authentic_at_or_below"]:
        return "appears authentic"
    return "inconclusive"


def fuse(scores, weights):
    """Pool {name: fake score or None} in log-odds, weighted."""
    pairs = [
        (float(weights.get(name, 1.0)), float(score))
        for name, score in scores.items()
        if score is not None and float(weights.get(name, 1.0)) > 0
    ]
    if not pairs:
        return None
    total = sum(weight for weight, _ in pairs)
    if total <= 0:
        return None
    pooled = sum(weight * logit(score) for weight, score in pairs) / total
    return sigmoid(pooled)


class _Upload:
    """Stand-in for a Flask upload: audio_detector wants .filename and .stream."""

    def __init__(self, path):
        self.path = Path(path)
        self.filename = self.path.name
        self.stream = self.path.open("rb")

    def close(self):
        self.stream.close()


def models_available():
    """Which audio models this checkout can score. Both only on the branch."""
    import audio_detector

    takes_model = "model" in inspect.signature(
        audio_detector.analyse_audio
    ).parameters
    return ("xlsr", "rf") if takes_model else ("rf",)


def score(path, model):
    """Score one file with one model, in-process. Returns (fake, label, raw)."""
    import audio_detector

    takes_model = "model" in inspect.signature(
        audio_detector.analyse_audio
    ).parameters
    upload = _Upload(path)
    try:
        if takes_model:
            result = audio_detector.analyse_audio(upload, model)
        else:
            result = audio_detector.analyse_audio(upload)
    finally:
        upload.close()
    result = dict(result)
    if "fake_probability" in result:
        fake = float(result["fake_probability"])
    elif "real_probability" in result:
        fake = 1.0 - float(result["real_probability"])
    else:
        raise ValueError("audio_detector returned no usable score")
    label = result.get("model") or result.get("model_key") or model
    return fake, label, result


def score_clip(path, args):
    models = models_available()
    scores = {}
    detail = {}
    for model in models:
        fake, label, raw = score(path, model)
        scores[model] = fake
        detail[model] = {"label": label, "fake": round(fake, 6), "raw": raw}
    fused = fuse(scores, args.weights)
    return {
        "path": str(path),
        "models": detail,
        "fused": {
            "fake": None if fused is None else round(fused, 6),
            "decision": decide(fused, args.thresholds),
            "weights": args.weights,
        },
    }


def show(result, args):
    for model, detail in result["models"].items():
        print(
            "  %-6s fake %-7.3f %-17s %s"
            % (
                model,
                detail["fake"],
                decide(detail["fake"], args.thresholds),
                detail["label"],
            )
        )
    fused = result["fused"]
    print(
        "  %-6s fake %-7s %-17s (weights %s)"
        % (
            "fused",
            "n/a" if fused["fake"] is None else "%.3f" % fused["fake"],
            fused["decision"],
            " : ".join("%s %.1f" % (k, v) for k, v in args.weights.items()),
        )
    )


def counts(rows, model, thresholds):
    tally = {
        "fake_caught": 0, "fake_missed": 0, "fake_unclear": 0,
        "real_cleared": 0, "real_flagged": 0, "real_unclear": 0, "missing": 0,
    }
    for is_fake, result in rows:
        if model == "fused":
            value = result["fused"]["fake"]
        else:
            value = (result["models"].get(model) or {}).get("fake")
        if value is None:
            tally["missing"] += 1
            continue
        verdict = decide(value, thresholds)
        if verdict == "inconclusive":
            tally["fake_unclear" if is_fake else "real_unclear"] += 1
        elif is_fake:
            tally["fake_caught" if verdict == "suspicious" else "fake_missed"] += 1
        else:
            tally["real_flagged" if verdict == "suspicious" else "real_cleared"] += 1
    return tally


def report(rows, thresholds, models):
    for name in list(models) + ["fused"]:
        tally = counts(rows, name, thresholds)
        fakes = tally["fake_caught"] + tally["fake_missed"] + tally["fake_unclear"]
        reals = tally["real_cleared"] + tally["real_flagged"] + tally["real_unclear"]
        print(
            "  %-6s fakes caught %d/%d, missed %d, unclear %d | "
            "real cleared %d/%d, flagged %d, unclear %d%s"
            % (
                name,
                tally["fake_caught"], fakes, tally["fake_missed"], tally["fake_unclear"],
                tally["real_cleared"], reals, tally["real_flagged"], tally["real_unclear"],
                "" if not tally["missing"] else ", %d missing" % tally["missing"],
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", help="one audio file to score and fuse")
    parser.add_argument("--real", help="folder of genuine clips")
    parser.add_argument("--fake", help="folder of AI-generated clips")
    parser.add_argument("--weight-xlsr", type=float, default=2.0)
    parser.add_argument("--weight-rf", type=float, default=1.0)
    parser.add_argument("--fake-at", type=float, default=THRESHOLDS["fake_at_or_above"])
    parser.add_argument("--real-at", type=float,
                        default=THRESHOLDS["authentic_at_or_below"])
    parser.add_argument("--out", help="write the per-clip results as JSON here")
    args = parser.parse_args()
    args.thresholds = {
        "fake_at_or_above": args.fake_at,
        "authentic_at_or_below": args.real_at,
    }
    args.weights = {"xlsr": args.weight_xlsr, "rf": args.weight_rf}

    if not args.file and not (args.real and args.fake):
        parser.error("give --file, or both --real and --fake")

    models = models_available()
    if len(models) < 2:
        raise SystemExit(
            "This checkout has only the RandomForest audio model, so there is nothing to "
            "fuse. Switch to the feature/audio-ensemble branch, where audio_detector also "
            "runs XLS-R."
        )

    if args.file:
        print("Scoring %s" % args.file)
        result = score_clip(args.file, args)
        show(result, args)
        print(
            "\n  thresholds: fake >= %.2f, real <= %.2f"
            % (args.fake_at, args.real_at)
        )
        print("  scores are uncalibrated; the fused number is a decision aid")
        if args.out:
            Path(args.out).write_text(json.dumps(result, indent=2) + "\n")
            print("  written to %s" % args.out)
        return

    rows = []
    for folder, is_fake in ((args.real, False), (args.fake, True)):
        for path in sorted(Path(folder).rglob("*")):
            if path.suffix.lower() not in AUDIO_EXTENSIONS:
                continue
            try:
                result = score_clip(path, args)
            except Exception as error:
                print("  skip %s: %s" % (path.name, str(error)[:120]))
                continue
            rows.append((is_fake, result))
            print(
                "  %-4s xlsr=%-7.3f rf=%-7.3f fused=%-7s %s"
                % (
                    "FAKE" if is_fake else "REAL",
                    result["models"]["xlsr"]["fake"],
                    result["models"]["rf"]["fake"],
                    "n/a" if result["fused"]["fake"] is None
                    else "%.3f" % result["fused"]["fake"],
                    path.name,
                )
            )

    if not rows:
        raise SystemExit("no clips scored; check the folders")
    print()
    report(rows, args.thresholds, models)
    print(
        "\n  thresholds: fake >= %.2f, real <= %.2f; weights xlsr %.1f : rf %.1f"
        % (args.fake_at, args.real_at, args.weight_xlsr, args.weight_rf)
    )
    if args.out:
        Path(args.out).write_text(
            json.dumps([result for _, result in rows], indent=2) + "\n"
        )
        print("  written to %s" % args.out)


if __name__ == "__main__":
    main()
