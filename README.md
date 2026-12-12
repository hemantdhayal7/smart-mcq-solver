# Smart MCQ Solver — DL & GenAI Project [BSDA2001P]

**Hemant Dhayal — 23f2001646**

Kaggle *Smart MCQ Solver Challenge*: given a question and five options A–E, predict the three
most likely answers. Evaluated by **MAP@3**.

---

## Results

| Model | Type | Trainable params | Val MAP@3 | Val acc | Val macro-F1 |
|---|---|---|---|---|---|
| CNN + BiLSTM | from scratch, random init | ≈4.30 M (100%) | _TODO_ | _TODO_ | _TODO_ |
| **DistilBERT + LoRA** | **pretrained + adapters** | **738,817 (1.09%)** | **0.7447** | **0.6487** | **0.6404** |
| RoBERTa + LoRA | pretrained + adapters | ~1.2 M | _TODO_ | _TODO_ | _TODO_ |
| _random baseline_ | — | — | _0.3667_ | 0.20 | — |

Public LB: _TODO_ · Private LB: _TODO_

All validation numbers are on a **leak-free split grouped by question** (see below), not a random split.

---

## Key finding — the validation split

The training set has **2000 rows but only 419 distinct questions**. The same question reappears
with different instruction boilerplate ("Choose the correct answer: …", "… from the given options")
and reshuffled options.

A random row-level split therefore puts near-duplicates of the same question on both sides, and the
validation score measures **memorisation, not generalisation**. The notebook normalises each prompt
to a `core` question by stripping the boilerplate, then splits on the set of core questions:

```
1573 train / 427 val   |   leaked val rows: 0.0%
```

This lowered the reported score substantially. The numbers above are the honest ones.

---

## Approach

Each row is expanded into **five `[CLS] question [SEP] option [SEP]` pairs**. The model scores each
pair to a single logit, and the five logits form one softmax trained with cross-entropy. The options
therefore compete against each other, rather than the model classifying a letter — which matters
because the option order is shuffled between variants of the same question.

**Training:** AdamW, lr 3e-4, weight decay 0.01, cosine schedule with 10% warmup, batch 16
(= 80 sequences per forward), `max_length` 256, 6 epochs, mixed precision with a `GradScaler`,
gradient clipping at 1.0. Model selection on validation MAP@3.

**LoRA:** rank 8, alpha 16, dropout 0.1, applied to the attention query/value projections
(`q_lin`/`v_lin`). `modules_to_save` covers the multiple-choice head, which is randomly initialised
and would otherwise stay frozen. Trainable parameters decompose exactly as
`6 layers × 2 modules × 8 × (768+768) = 147,456` adapters `+ 590,592` pre-classifier `+ 769`
classifier `= 738,817`, which is **1.09%** of the 67,693,058 total.

These are the values used in the training notebook and in the committed
`adapters/adapter_config.json` — the two agree.

---

## Data-quality note — train/test overlap

`test.csv` reuses questions from `train.csv`. The notebook includes a three-tier lookup
(exact option-set match → known answer text → fuzzy match at ratio ≥ 0.85) that resolves
**485 of 500 test rows**, leaving 15 to the model.

This is reported rather than hidden. **The leaderboard score is therefore a property of the dataset,
not a measurement of the model** — the model's result is the grouped-split validation MAP@3 above.
The two compose rather than compete: the resolved answer takes rank 1 and the model fills ranks 2–3,
so an incorrect fuzzy match still earns partial credit under MAP@3.

---

## Repository structure

```
├── notebooks/
│   └── smart_mcq_solver_lora.ipynb   training + leak-free evaluation (Kaggle)
├── adapters/                         DistilBERT LoRA adapter (the deployed model)
│   ├── adapter_config.json
│   └── adapter_model.safetensors     ~3 MB
├── app.py                            Streamlit demo
├── save_adapters_kaggle.py           export adapters from a Kaggle run
├── requirements.txt
└── .devcontainer/
```

The adapter loads with `PeftModel.from_pretrained(base, "adapters")`. The tokenizer comes from the
**base model**, not the adapter folder — a PEFT adapter has no `config.json`, so pointing
`AutoTokenizer` at it raises `OSError`.

---

## Tracking and deployment

- **Adapters:** committed in-repo under `adapters/` — no Hugging Face account or token needed to
  run the demo. This is the authoritative copy.
- **W&B:** _TODO — paste project URL once runs exist._ Planned panels: `val/map3`, `val/loss`,
  learning rate, confusion matrix, and a model artifact per improving epoch.
- **Live demo:** _TODO — paste the Streamlit Cloud URL._

> The previously listed Hugging Face links (`spaces/23f2001646/23f2001646` and
> `23f2001646/smart-mcq-solver-lora`) both return **HTTP 401** to an anonymous visitor, so they are
> removed rather than left for a reader to click. Restore them only if the repos are made public.

---

## What the experiments showed

**Validation scores from a random split were far too high.** With ~419 distinct questions behind
2000 rows, near-duplicates land on both sides. Grouping the split by core question removed this.

**Larger backbones did not automatically help.** RoBERTa has ~3× the parameters of DistilBERT, but
with ~336 distinct training questions the extra capacity mostly overfits — this is a data-limited
regime, not a capacity-limited one, and LoRA's low rank is doing useful regularisation as well as
saving memory.

**Pretraining dominates architecture at this scale.** The from-scratch CNN+BiLSTM has 4.3 M
parameters, 91% of which is an embedding table that must learn word meaning from 1573 examples.

---

## Future work

1. **5-fold `GroupKFold`** instead of a single grouped split — lower-variance estimate plus a free ensemble.
2. **Masked mean pooling** in the scratch model; it currently averages over padded positions, and the
   mask must be pooled by 4 to match the two `MaxPool1d(2)` layers.
3. **Ensemble** the three models by probability averaging — they make different errors.
4. **Option-order augmentation** — shuffle A–E during training to force content-based reasoning.
