# nanoGPT multitask-learning experiment

A small, reproducible educational experiment inspired by the central hypothesis in
Radford et al. (2019), *Language Models are Unsupervised Multitask Learners*.

This is **not** a reproduction of GPT-2's original WebText training run. It tests a
narrow hypothesis: with the same small GPT architecture and training-token budget,
does mixing three task-formatted datasets change performance on held-out examples?

## Tasks and data

- English -> French translation: `Helsinki-NLP/opus_books`, config `en-fr`
- Dialogue summarization: `Samsung/samsum`
- Context-based QA: `rajpurkar/squad`

The preparation script creates deterministic train/validation/test splits from
each source's training split. Test examples are never included in training.
For a publication-grade study, document dataset versions/licences and use official
benchmark test splits where possible.

## Colab setup

1. Open a new Google Colab notebook and select Runtime -> Change runtime type -> GPU.
2. Upload/extract this ZIP into `/content/`.
3. Run:

```bash
!git clone https://github.com/karpathy/nanoGPT.git
%cd /content/nanoGPT
!pip -q install datasets tiktoken rouge-score sacrebleu matplotlib pandas
```

4. Copy this package into the nanoGPT directory (adjust the path if you extracted elsewhere):

```bash
!cp -r /content/nanogpt_multitask_research/* /content/nanoGPT/
%cd /content/nanoGPT
!python patch_train.py
```

5. Prepare data:

```bash
!python prepare_data.py
```

6. Smoke-test one short run first:

```bash
!python run_experiments.py --max_iters 30 --eval_interval 10 --models multitask
```

7. Run the main experiment:

```bash
!python run_experiments.py --max_iters 500 --eval_interval 50
```

8. Evaluate checkpoints and create plots:

```bash
!python evaluate.py --limit 100
!python plot_results.py
```

Outputs are written to `results/` and model checkpoints to `out-*`.

## Experimental conditions

- `translation`: translation examples only
- `summarization`: summarization examples only
- `qa`: question-answering examples only
- `multitask`: equal number of training examples from all three tasks, shuffled

All four models use the same model architecture, tokenizer, optimizer, batch size,
context length, training steps, and random seed. Thus each run processes the same
number of training tokens (apart from the final partial iteration, which does not
occur in this fixed-length setup). The multitask condition allocates its token
budget across three tasks.

## Important limitations

- These are small models and relatively small datasets. Results are a pilot, not
  evidence that scaling task diversity always helps.
- This setup trains from random initialization. It is not the same as GPT-2's
  large-scale pretraining on WebText.
- The model is trained on the entire formatted sequence, including prompt tokens,
  using the standard nanoGPT next-token loss. This intentionally mirrors
  autoregressive language modelling; it is not answer-only supervised fine-tuning.
- A model's validation loss on its own condition's validation stream is not directly
  comparable across different task mixtures. Use per-task held-out generation
  metrics for the cross-condition comparison.
- Exact match is strict. Translation and summarization are better interpreted with
  BLEU / ROUGE-L plus manual inspection.
- Dataset preprocessing uses a fixed random split of each source training set.
  For stronger research, use the benchmark's official test split and report versions.

## Recommended follow-up

Repeat each condition with at least 3 seeds (e.g. 17, 42, 123), report mean and
standard deviation, and increase the training set / model only after the pipeline
works. The scripts support this with `--seed`; each seed writes to a separate
checkpoint directory such as `out-multitask-seed42`. Do not claim zero-shot transfer to a genuinely unseen task from this
three-task experiment: that requires a separate held-out-task design.
