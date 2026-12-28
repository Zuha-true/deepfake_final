"""Score a labelled audio dataset with XLS-R, the RandomForest, AASIST4 and their fused verdict.

Additive only: this file changes nothing else. Run it from the repository root.

First look at what is there, without scoring anything:

    python tools/evaluate_audio.py --data ~/Downloads/deepfake_audio --list

Then score a sample:

    python tools/evaluate_audio.py --data ~/Downloads/deepfake_audio --per-folder 25

The dataset is expected as one folder of genuine recordings plus one folder per
generator:

    deepfake_audio/
      real_samples/          label: real
      OpenAI/                label: fake
      xTTS/                  seedtts_files/  FlashSpeech/  VoiceBox/
      VALLE/  NaturalSpeech3/  PromptTTS2/   label: fake

Every folder other than the real one is treated as fake. Each clip is decoded
once and scored by all three models, then the fused score is computed.

Reading the table: each model column shows the share it catches at ITS OWN
decision point, because the three models do not share a scale. XLS-R and the
RandomForest cut at 0.5 on their fake probability; AASIST4 uses its published
equal-error-rate threshold, which is a probability cut of about 0.69. The fused
column pools the three after moving each model's own cut to 0.5, so no model is
penalised for where its authors put the line.

Sampling is deterministic for a given --seed. Ctrl-C stops early and still
prints what finished.

Speed: XLS-R and AASIST4 dominate, roughly a few seconds per clip each on a Mac
CPU, so budget about 4 to 8 seconds per clip for all three. Start with 25 per
folder and read the measured s/clip line before scaling up. AASIST4 needs its
2.3 GB download on first use (2.33 GB of inference files only, not the 5.3 GB repository); if it
is unavailable the run continues with XLS-R, the RandomForest and their fused
verdict, and says so.
"""

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = Path(__file__).resolve().parent
for entry in (str(REPO_ROOT), str(TOOLS_DIR)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

AUDIO_EXTENSIONS = {
    ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".webm", ".mpeg",
}


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def logit(p):
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def recentre(score, native_cut):
    """Move a model's own decision point to 0.5 so pooling treats all models alike."""
    if score is None:
        return None
    if native_cut is None:
        return score
    return sigmoid(logit(score) - logit(native_cut))


def pool(scores, weights):
    pairs = [
        (float(weights.get(name, 1.0)), float(score))
        for name, score in scores.items()
        if score is not None and float(weights.get(name, 1.0)) > 0
    ]
    if not pairs:
        return None
    total = sum(weight for weight, _ in pairs)
    return sigmoid(sum(weight * logit(score) for weight, score in pairs) / total)


def folders(data, real_name):
    if not data.is_dir():
        raise SystemExit("no such folder: %s" % data)
    real = data / real_name
    if not real.is_dir():
        raise SystemExit(
            "expected a folder called %r inside %s; found %s"
            % (real_name, data,
               ", ".join(sorted(p.name for p in data.iterdir() if p.is_dir())) or "nothing")
        )
    generators = sorted(p for p in data.iterdir() if p.is_dir() and p.name != real_name)
    if not generators:
        raise SystemExit("no generator folders found next to %s" % real)
    return real, generators


def clips(folder):
    return sorted(
        path for path in folder.rglob("*") if path.suffix.lower() in AUDIO_EXTENSIONS
    )


def sample(paths, count, rng):
    if count and count < len(paths):
        return sorted(rng.sample(paths, count))
    return paths


def models_available():
    import audio_detector

    return hasattr(audio_detector, "analyse_audio_fused")


def score_clip(path, weights, max_seconds, aasist4, aasist4_cut):
    """Score one file with every model. Returns a row, or a skip reason."""
    import audio_detector as ad

    wav, sr = ad._decode(path)
    duration = float(wav.shape[-1]) / sr if sr else 0.0
    if max_seconds and duration > max_seconds:
        return {"skipped": "longer than %d s" % max_seconds}
    try:
        xlsr = float(ad._score_xlsr(wav, sr))
    except Exception as error:
        return {"skipped": "XLS-R: %s" % str(error)[:80]}
    try:
        rf, windows = ad._score_rf(wav, sr)
    except Exception:
        rf, windows = None, 0

    a4 = None
    if aasist4 is not None:
        try:
            a4 = aasist4.score_files([str(path)])[0]["p_fake"]
        except Exception as error:
            return {"skipped": "AASIST4: %s" % str(error)[:80]}

    cut = ad.THRESHOLD
    fused = pool(
        {
            "xlsr": recentre(xlsr, cut),
            "rf": recentre(rf, cut),
            "aasist4": recentre(a4, aasist4_cut),
        },
        weights,
    )
    return {
        "duration": round(duration, 2),
        "xlsr": round(xlsr, 6),
        "rf": None if rf is None else round(float(rf), 6),
        "aasist4": None if a4 is None else round(float(a4), 6),
        "fused": None if fused is None else round(float(fused), 6),
        "windows": windows,
    }


def run_folder(name, paths, args, rows, skipped, aasist4):
    started = time.time()
    done = 0
    for path in paths:
        result = score_clip(path, args.weights, args.max_seconds, aasist4, args.aasist4_cut)
        if result is None or "skipped" in result:
            skipped.append((str(path), (result or {}).get("skipped", "unreadable")))
            continue
        rows.append(dict(result, path=str(path), folder=name))
        done += 1
    return done, time.time() - started


def caught(row, key, cuts):
    score = row[key]
    if score is None:
        return None
    return score >= cuts[key]


def summarise(rows, cuts):
    table = {}
    keys = ("xlsr", "rf", "aasist4", "fused")
    for row in rows:
        entry = table.setdefault(row["folder"], {"n": 0, "hits": {k: 0 for k in keys}})
        entry["n"] += 1
        for key in keys:
            if caught(row, key, cuts):
                entry["hits"][key] += 1
    return table


def print_table(table, real_name, cuts):
    width = max([len(name) for name in table] + [len(real_name), 14])
    print()
    print("  %-*s %5s %9s %13s %9s %9s" % (width, "folder", "n", "XLS-R", "RandomForest", "AASIST4", "fused"))
    for name in sorted(table):
        entry = table[name]
        n = entry["n"]
        cells = []
        for key in ("xlsr", "rf", "aasist4", "fused"):
            if cuts.get(key) is None:
                cells.append("      n/a")
                continue
            value = 100.0 * entry["hits"][key] / n if n else 0.0
            cells.append(("FP %5.1f%%" % value) if name == real_name else ("%5.1f%%" % value))
        print("  %-*s %5d %9s %13s %9s %9s" % (width, name, n, *cells))
    print()
    print("  fake folders: share caught at each model's own cut. %s: share wrongly flagged." % real_name)


def totals(rows, real_name, cuts):
    fakes = [row for row in rows if row["folder"] != real_name]
    reals = [row for row in rows if row["folder"] == real_name]
    print()
    for key, label in (
        ("xlsr", "XLS-R"), ("rf", "RandomForest"), ("aasist4", "AASIST4"), ("fused", "fused"),
    ):
        if cuts.get(key) is None:
            print("  %-13s not run" % label)
            continue
        caught_fakes = sum(1 for row in fakes if caught(row, key, cuts))
        scored_fakes = sum(1 for row in fakes if row[key] is not None)
        flagged = sum(1 for row in reals if caught(row, key, cuts))
        scored_reals = sum(1 for row in reals if row[key] is not None)
        print(
            "  %-13s fakes caught %d/%d (%.1f%%)   real flagged %d/%d (%.1f%%)"
            % (
                label,
                caught_fakes, scored_fakes,
                100.0 * caught_fakes / scored_fakes if scored_fakes else 0.0,
                flagged, scored_reals,
                100.0 * flagged / scored_reals if scored_reals else 0.0,
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder holding real_samples/ and one folder per generator")
    parser.add_argument("--real-dir", default="real_samples", help="name of the genuine-recordings folder")
    parser.add_argument("--per-folder", type=int, default=25,
                        help="clips to score per folder; 0 scores everything (default 25)")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed, for repeatable samples")
    parser.add_argument("--weights", default="aasist4=2,xlsr=1,rf=1",
                        help="fused weights, e.g. aasist4=2,xlsr=1,rf=0 (default aasist4=2,xlsr=1,rf=1)")
    parser.add_argument("--no-aasist4", action="store_true", help="skip AASIST4 entirely")
    parser.add_argument("--model-path", help="local AASIST4 folder instead of downloading")
    parser.add_argument("--cache-dir", help="where to put the AASIST4 download (default: the Hugging Face cache)")
    parser.add_argument("--max-seconds", type=float, default=60.0,
                        help="skip clips longer than this (default 60)")
    parser.add_argument("--out", help="write one row per clip as CSV here")
    parser.add_argument("--list", action="store_true", help="show the folders and counts, score nothing")
    args = parser.parse_args()

    data = Path(args.data).expanduser()
    real_dir, generators = folders(data, args.real_dir)

    print("dataset: %s" % data)
    print("real:    %s (%d clips)" % (real_dir.name, len(clips(real_dir))))
    total = 0
    for folder in generators:
        count = len(clips(folder))
        total += count
        print("fake:    %-16s (%d clips)" % (folder.name, count))
    if args.list:
        print("\n%d fake clips across %d generators. Nothing scored." % (total, len(generators)))
        return

    if not models_available():
        raise SystemExit(
            "This checkout has only the RandomForest audio model, so there is nothing to "
            "compare. Switch to the feature/audio-ensemble branch."
        )

    import audio_detector as ad

    weights = {}
    for part in args.weights.split(","):
        name, _, value = part.partition("=")
        weights[name.strip()] = float(value)
    args.weights = weights

    aasist4 = None
    args.aasist4_cut = None
    if not args.no_aasist4:
        try:
            from aasist4_score import Aasist4, Unavailable

            aasist4 = Aasist4(model_path=args.model_path, cache_dir=args.cache_dir)
            # its own decision point, expressed as a fake probability
            args.aasist4_cut = sigmoid(-aasist4.threshold)
            print("\nAASIST4 ready; its own cut is a fake probability of %.3f" % args.aasist4_cut)
        except Unavailable as error:
            aasist4 = None
            print("\nAASIST4 unavailable, continuing without it:\n  %s" % error)
        except Exception as error:  # never let one model kill the run
            aasist4 = None
            print("\nAASIST4 unavailable, continuing without it: %s" % str(error)[:200])

    cuts = {
        "xlsr": ad.THRESHOLD,
        "rf": ad.THRESHOLD,
        "aasist4": args.aasist4_cut if aasist4 is not None else None,
        "fused": 0.5,
    }
    if aasist4 is None:
        weights.pop("aasist4", None)

    print(
        "\ncuts: XLS-R %.2f, RandomForest %.2f, AASIST4 %s, fused 0.50; weights %s"
        % (
            cuts["xlsr"], cuts["rf"],
            "%.3f" % cuts["aasist4"] if cuts["aasist4"] else "n/a",
            " ".join("%s %.1f" % (k, v) for k, v in sorted(weights.items())),
        )
    )
    print("up to %s clips per folder, seed %d\n" % (args.per_folder or "all", args.seed))

    rng = random.Random(args.seed)
    rows, skipped = [], []
    plan = [(real_dir.name, sample(clips(real_dir), args.per_folder, rng))]
    for folder in generators:
        plan.append((folder.name, sample(clips(folder), args.per_folder, rng)))

    started = time.time()
    try:
        for index, (name, paths) in enumerate(plan):
            print("  scoring %-16s %3d clips ..." % (name, len(paths)), end="", flush=True)
            done, elapsed = run_folder(name, paths, args, rows, skipped, aasist4)
            print(" done in %6.1f s (%.2f s/clip)" % (elapsed, elapsed / done if done else 0.0),
                  flush=True)
            if index == 0 and done and len(plan) > 1:
                remaining = sum(len(paths) for _, paths in plan[1:])
                print("  measured %.2f s/clip, so the rest takes about %.1f minutes"
                      % (elapsed / done, remaining * (elapsed / done) / 60.0))
    except KeyboardInterrupt:
        print("\n  stopped early; reporting what finished")

    if not rows:
        raise SystemExit("nothing scored")

    table = summarise(rows, cuts)
    print_table(table, real_dir.name, cuts)
    totals(rows, real_dir.name, cuts)
    elapsed = time.time() - started
    print("\n  %d clips scored in %.1f s (%.2f s/clip). %d skipped."
          % (len(rows), elapsed, elapsed / len(rows), len(skipped)))
    if skipped:
        print("  first skipped files:")
        for path, reason in skipped[:5]:
            print("    %s: %s" % (Path(path).name, reason))

    if args.out:
        with open(args.out, "w", newline="") as handle:
            fields = ["folder", "path", "duration", "xlsr", "rf", "aasist4", "fused", "windows"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key) for key in fields})
        print("  per-clip rows written to %s" % args.out)


if __name__ == "__main__":
    main()
