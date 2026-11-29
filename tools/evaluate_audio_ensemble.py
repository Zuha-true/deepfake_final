"""Compare the two audio models (XLS-R and RandomForest) on your own labelled clips.

Usage:
    python tools/evaluate_audio_ensemble.py --real path/to/real_clips --fake path/to/fake_clips

Put genuine recordings in one folder and AI-generated ones (ElevenLabs etc.) in the other.
It prints each clip's two scores, then accuracy, fakes caught and real clips flagged per model.
Scores are not combined.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audio_detector as ad  # noqa: E402

EXTS = {"." + e for e in ad.ALLOWED_EXTENSIONS}


def score_folder(folder, label):
    rows = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in EXTS:
            continue
        try:
            wav, sr = ad._decode(path)
            p_x = ad._score_xlsr(wav, sr)
            p_r, _ = ad._score_rf(wav, sr)
        except Exception as exc:  # keep going on unreadable files
            print(f"  skip {path.name}: {exc}")
            continue
        rows.append((label, p_x, p_r))
        rf_text = "  n/a " if p_r is None else f"{p_r:.3f}"
        print(f"  {'FAKE' if label else 'REAL'}  xlsr={p_x:.3f}  rf={rf_text}  {path.name}")
    return rows


def report(name, rows, predict):
    tp = sum(1 for y, *p in rows if y and predict(*p))
    tn = sum(1 for y, *p in rows if not y and not predict(*p))
    n_fake = sum(1 for y, *_ in rows if y)
    n_real = len(rows) - n_fake
    acc = (tp + tn) / len(rows)
    print(f"{name:<28} acc={acc:.3f}  fake caught={tp}/{n_fake}  real flagged={n_real - tn}/{n_real}")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--fake", required=True)
    args = ap.parse_args()

    ad.get_rf()
    ad.get_model()
    print("Scoring clips...")
    rows = score_folder(args.real, 0) + score_folder(args.fake, 1)
    if not rows or len({y for y, *_ in rows}) < 2:
        sys.exit("Need at least one readable clip in each folder.")

    print()
    report("XLS-R alone", rows, lambda px, pr: px >= ad.THRESHOLD)
    report("RandomForest alone", rows, lambda px, pr: pr is not None and pr >= 0.5)
    print("RandomForest counts clips it cannot score (under 1 s of speech) as not caught.")


if __name__ == "__main__":
    main()
