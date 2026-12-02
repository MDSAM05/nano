import argparse
import csv
import os
import re
import subprocess
import sys
from pathlib import Path

PATTERN = re.compile(
    r"step\s+(\d+): train loss ([0-9.]+), val loss ([0-9.]+)"
)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_iters", type=int, default=500)
    ap.add_argument("--eval_interval", type=int, default=50)
    ap.add_argument("--models", nargs="+",
                    default=["translation", "summarization", "qa", "multitask"])
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    Path("results").mkdir(exist_ok=True)
    log_csv = Path("results/training_metrics.csv")
    write_header = not log_csv.exists()

    with log_csv.open("a", newline="") as fcsv:
        writer = csv.DictWriter(
            fcsv, fieldnames=["model", "seed", "step", "train_loss", "val_loss"]
        )
        if write_header:
            writer.writeheader()

        for name in args.models:
            out_dir = f"out-{name}-seed{args.seed}"
            cmd = [
                sys.executable, "train.py", "config/exp.py",
                f"--dataset={name}",
                f"--out_dir={out_dir}",
                f"--max_iters={args.max_iters}",
                f"--lr_decay_iters={args.max_iters}",
                f"--eval_interval={args.eval_interval}",
                "--eval_iters=20",
                f"--seed={args.seed}",
                "--compile=False",
            ]
            print("\nRUNNING:", " ".join(cmd), flush=True)
            proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1
            )
            log_path = Path("results") / f"train_{name}_seed{args.seed}.log"
            with log_path.open("w") as log:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    m = PATTERN.search(line)
                    if m:
                        writer.writerow({
                            "model": name,
                            "seed": args.seed,
                            "step": int(m.group(1)),
                            "train_loss": float(m.group(2)),
                            "val_loss": float(m.group(3)),
                        })
                        fcsv.flush()
            code = proc.wait()
            if code != 0:
                raise SystemExit(f"Training {name} failed with exit code {code}")
            if not Path(out_dir, "ckpt.pt").exists():
                raise SystemExit(f"Missing checkpoint: {out_dir}/ckpt.pt")
            print(f"Finished {name}; checkpoint saved in {out_dir}/ckpt.pt")

if __name__ == "__main__":
    main()
