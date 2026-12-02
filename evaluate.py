import argparse
import csv
import json
import re
from pathlib import Path

import torch
import tiktoken
from rouge_score import rouge_scorer
import sacrebleu

from model import GPT, GPTConfig

TASKS = ["translation", "summarization", "qa"]

def normalize(s):
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    return " ".join(s.split())

def load_examples(path, limit):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows

@torch.no_grad()
def generate(model, enc, prompt, device, max_new_tokens=64):
    ids = enc.encode(prompt)
    ids = ids[-model.config.block_size:]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    y = model.generate(x, max_new_tokens=max_new_tokens, temperature=0.8, top_k=20)
    new_ids = y[0, len(ids):].tolist()
    if enc.eot_token in new_ids:
        new_ids = new_ids[:new_ids.index(enc.eot_token)]
    return enc.decode(new_ids).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["translation", "summarization", "qa", "multitask"])
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = tiktoken.get_encoding("gpt2")
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    Path("results").mkdir(exist_ok=True)
    output_rows = []

    for model_name in args.models:
        ckpt_path = Path(f"out-{model_name}-seed{args.seed}") / "ckpt.pt"
        if not ckpt_path.exists():
            print(f"Skipping {model_name}: {ckpt_path} not found")
            continue

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model_args = ckpt["model_args"]
        model = GPT(GPTConfig(**model_args))
        state = ckpt["model"]
        # Support checkpoints saved from torch.compile.
        state = {k.replace("_orig_mod.", ""): v for k, v in state.items()}
        model.load_state_dict(state)
        model.to(device).eval()

        for task in TASKS:
            examples = load_examples(f"results/test_{task}.jsonl", args.limit)
            exact = []
            f1s = []
            rouge_l = []
            bleu = []
            prediction_path = Path("results") / f"predictions_{model_name}_{task}.jsonl"

            with prediction_path.open("w", encoding="utf-8") as pf:
                for row in examples:
                    pred = generate(
                        model, enc, row["prompt"], device,
                        max_new_tokens=args.max_new_tokens
                    )
                    ref = row["target"]
                    exact.append(float(normalize(pred) == normalize(ref)))
                    rouge_l.append(rouge.score(ref, pred)["rougeL"].fmeasure)
                    bleu.append(sacrebleu.sentence_bleu(pred, [ref]).score)
                    pf.write(json.dumps(
                        {"prompt": row["prompt"], "reference": ref, "prediction": pred},
                        ensure_ascii=False
                    ) + "\n")

            output_rows.append({
                "model": model_name,
                "seed": args.seed,
                "task": task,
                "n": len(examples),
                "exact_match": sum(exact) / max(1, len(exact)),
                "rougeL": sum(rouge_l) / max(1, len(rouge_l)),
                "sentence_bleu": sum(bleu) / max(1, len(bleu)),
            })
            print(output_rows[-1])
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if output_rows:
        with open("results/evaluation_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(output_rows[0].keys()))
            writer.writeheader()
            writer.writerows(output_rows)
        print("Saved results/evaluation_metrics.csv")

if __name__ == "__main__":
    main()
