import os
import json
import pickle
import random
from pathlib import Path

import numpy as np
import tiktoken
from datasets import load_dataset

SEED = 42
MAX_TRAIN = 2500
MAX_VAL = 250
MAX_TEST = 250
MAX_PROMPT_TOKENS = 190
MAX_TARGET_TOKENS = 64
ENC = tiktoken.get_encoding("gpt2")
EOT = ENC.eot_token
VOCAB_SIZE_PADDED = 50304

ROOT = Path("data")
RESULTS = Path("results")
ROOT.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

def safe_text(value):
    return " ".join(str(value).replace("\n", " ").split())

def clip_prompt(prompt):
    ids = ENC.encode(prompt)
    if len(ids) <= MAX_PROMPT_TOKENS:
        return prompt
    # Preserve the task prefix and the end of the prompt (often the question).
    kept = ids[:70] + ids[-(MAX_PROMPT_TOKENS - 70):]
    return ENC.decode(kept)

def make_record(task, row):
    if task == "translation":
        pair = row["translation"]
        source = safe_text(pair["en"])
        target = safe_text(pair["fr"])
        prompt = f"Task: Translate English to French\nInput: {source}\nOutput:"
    elif task == "summarization":
        source = safe_text(row["dialogue"])
        target = safe_text(row["summary"])
        prompt = f"Task: Summarize the dialogue\nInput: {source}\nOutput:"
    elif task == "qa":
        context = safe_text(row["context"])
        question = safe_text(row["question"])
        answers = row["answers"]["text"]
        if not answers:
            return None
        target = safe_text(answers[0])
        prompt = (
            "Task: Answer the question using the context\n"
            f"Context: {context}\nQuestion: {question}\nAnswer:"
        )
    else:
        raise ValueError(task)

    if task != "qa" and not source:
        return None
    if not target:
        return None

    prompt = clip_prompt(prompt)
    target_ids = ENC.encode(target)[:MAX_TARGET_TOKENS]
    target = ENC.decode(target_ids).strip()
    if not target:
        return None
    return {"prompt": prompt, "target": target}

def load_task(task):
    print(f"Loading {task}...")
    if task == "translation":
        ds = load_dataset("Helsinki-NLP/opus_books", "en-fr", split="train")
    elif task == "summarization":
        ds = load_dataset("Samsung/samsum", split="train")
    elif task == "qa":
        ds = load_dataset("rajpurkar/squad", split="train")
    else:
        raise ValueError(task)

    ds = ds.shuffle(seed=SEED)
    wanted = MAX_TRAIN + MAX_VAL + MAX_TEST
    ds = ds.select(range(min(len(ds), wanted * 2)))

    records = []
    for row in ds:
        rec = make_record(task, row)
        if rec is not None:
            records.append(rec)
        if len(records) >= wanted:
            break

    if len(records) < 100:
        raise RuntimeError(f"Only {len(records)} usable {task} records; dataset loading may have changed.")

    n_train = min(MAX_TRAIN, int(len(records) * 0.80))
    n_val = min(MAX_VAL, int(len(records) * 0.10))
    train = records[:n_train]
    val = records[n_train:n_train+n_val]
    test = records[n_train+n_val:n_train+n_val+MAX_TEST]

    # If a source has fewer records than requested, still require nonempty splits.
    if not train or not val or not test:
        raise RuntimeError(f"Empty split for {task}; lower MAX_* constants.")

    print(f"{task}: train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test

def serialize(records):
    chunks = []
    for rec in records:
        ids = ENC.encode(rec["prompt"] + " " + rec["target"])
        # Limit full sequence to the model context length, retaining the target end.
        ids = ids[:255]
        chunks.extend(ids)
        chunks.append(EOT)
    return np.asarray(chunks, dtype=np.uint16)

def write_condition(name, train_records, val_records):
    out = ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    train_ids = serialize(train_records)
    val_ids = serialize(val_records)
    if len(train_ids) <= 256 or len(val_ids) <= 256:
        raise RuntimeError(f"{name}: not enough tokens for block_size=256")
    train_ids.tofile(out / "train.bin")
    val_ids.tofile(out / "val.bin")
    with open(out / "meta.pkl", "wb") as f:
        pickle.dump({"vocab_size": VOCAB_SIZE_PADDED, "tokenizer": "gpt2"}, f)
    print(f"Wrote {name}: {len(train_ids):,} train tokens, {len(val_ids):,} val tokens")

def main():
    random.seed(SEED)
    tasks = ["translation", "summarization", "qa"]
    splits = {t: load_task(t) for t in tasks}

    for task in tasks:
        train, val, test = splits[task]
        write_condition(task, train, val)
        with open(RESULTS / f"test_{task}.jsonl", "w", encoding="utf-8") as f:
            for rec in test:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Balanced by number of examples, then shuffled. Each task contributes the same
    # number of examples (MAX_TRAIN is capped per task).
    multi_train = []
    multi_val = []
    for task in tasks:
        multi_train.extend(splits[task][0])
        multi_val.extend(splits[task][1])
    random.Random(SEED).shuffle(multi_train)
    random.Random(SEED + 1).shuffle(multi_val)
    write_condition("multitask", multi_train, multi_val)

    with open(RESULTS / "dataset_summary.json", "w") as f:
        json.dump({
            t: {"train": len(splits[t][0]), "val": len(splits[t][1]), "test": len(splits[t][2])}
            for t in tasks
        }, f, indent=2)
    print("Dataset preparation complete.")

if __name__ == "__main__":
    main()
