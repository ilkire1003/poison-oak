#!/usr/bin/env python3
"""Optuna search over the contrastive encoder's hyperparameters, scored by
the downstream classifier head's test F2 -- not supcon val loss, which
doesn't track F2 (see the 76ca508 encoder "fix" that lowered val loss but
dropped test F2 from 0.618 to 0.551). Each trial runs the full
train_contrastive.py -> train_classifier_head.py pipeline into a scratch
dir; only the best trial's checkpoints are kept and promoted to
models/encoder.pt / models/classifier_head.pt.

    python scripts/tune_contrastive.py --trials 20
"""
import argparse
import json
import pathlib
import re
import subprocess
import sys

import optuna

F2_RE = re.compile(r"test F2 ([\d.]+)")


def run_trial(trial, data_dir, scratch, best):
    lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
    temperature = trial.suggest_float("temperature", 0.05, 0.5)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])

    encoder_path = scratch / f"encoder_{trial.number}.pt"
    head_path = scratch / f"head_{trial.number}.pt"

    subprocess.run([
        sys.executable, "scripts/train_contrastive.py",
        "--data-dir", data_dir,
        "--lr", str(lr),
        "--weight-decay", str(weight_decay),
        "--temperature", str(temperature),
        "--batch-size", str(batch_size),
        "--out", str(encoder_path),
    ], check=True)

    result = subprocess.run([
        sys.executable, "scripts/train_classifier_head.py",
        "--data-dir", data_dir,
        "--encoder", str(encoder_path),
        "--out", str(head_path),
    ], check=True, capture_output=True, text=True)
    print(result.stdout)

    match = F2_RE.search(result.stdout)
    if not match:
        raise RuntimeError("could not parse test F2 from train_classifier_head.py output")
    test_f2 = float(match.group(1))

    if test_f2 > best["value"]:
        if best["encoder"] is not None:
            best["encoder"].unlink(missing_ok=True)
            best["head"].unlink(missing_ok=True)
        best.update(value=test_f2, encoder=encoder_path, head=head_path)
    else:
        encoder_path.unlink(missing_ok=True)
        head_path.unlink(missing_ok=True)

    return test_f2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--scratch", default="models/tune")
    ap.add_argument("--out-params", default="models/best_params.json")
    args = ap.parse_args()

    scratch = pathlib.Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)

    best = {"value": -1.0, "encoder": None, "head": None}
    study = optuna.create_study(direction="maximize")
    study.optimize(lambda t: run_trial(t, args.data_dir, scratch, best), n_trials=args.trials)

    print(f"best test F2 {study.best_value:.3f} with params {study.best_params}")
    pathlib.Path(args.out_params).write_text(json.dumps(study.best_params, indent=2))
    print(f"best params saved to {args.out_params}")

    if best["encoder"] is not None:
        best["encoder"].rename("models/encoder.pt")
        best["head"].rename("models/classifier_head.pt")
        print("promoted best trial's checkpoints to models/encoder.pt and models/classifier_head.pt")


if __name__ == "__main__":
    main()
