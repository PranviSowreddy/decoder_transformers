# Bonus Ablation: No Positional Embeddings (Model H / Telugu)

This tests what breaks when the decoder-only Transformer gets **no positional signal at all**.
`model/model.py` now supports this natively via a `use_pos_emb` config flag (default `true`, so the
standard Model H/Model L checkpoints are completely unaffected): when `false`, no
`position_embedding` table is even created, and the forward pass feeds the blocks
`token_embedding(x)` alone instead of `token_embedding(x) + position_embedding(pos)`. Everything
else — attention, blocks, causal mask, training script, eval scripts, attention toolkit — is reused
byte-for-byte from the main Model H pipeline.

## Why this should hurt, mechanistically

Self-attention (`softmax(QK^T/sqrt(d_k) + mask) V`) is a permutation-*equivariant* operation over
the sequence: reorder the input tokens (respecting the causal mask) and the output at each position
reorders identically — the operation itself has no notion of "position 3" vs "position 30", only of
*which other tokens* are visible to attend to. The only place position ever entered the model was
the added `position_embedding` vector. Remove it, and every layer's input at every position is a
function of token identity alone; two identical tokens at different positions become genuinely
indistinguishable to the whole network (not just to attention). We expect this to specifically break:
- **Word order / syntax** — Telugu morphology and agglutinative suffixation depend on relative
  order; without position, the model can still learn *which tokens tend to co-occur* (a bag-of-tokens
  signal, still available through content-based attention) but not *in what order* to produce them.
- **The causal mask still prevents attending to the future**, so the model remains a valid
  autoregressive LM (it can't cheat), but it loses any ability to distinguish "the token 2 back" from
  "the token 20 back" other than via content.

## Files

- `configs/config_no_pos.json` — identical architecture/hyperparameters to
  `telugu/configs/config.json`, with `"use_pos_emb": false`. Parameter count: 24.02M
  (vs. 24.55M for the standard model — the ~0.52M difference is exactly the removed
  `max_seq_len(1024) × d_model(512)` position embedding table).
- `kaggle_upload/` — just the 3 changed/new files (`model.py`, `config.py`, `config_h_no_pos.json`),
  in case you'd rather add a new version to your *existing* Kaggle dataset instead of uploading a
  fresh one.
- `bonus_telugu/` (gitignored — local-only, not part of the git repo) — a **complete, self-contained
  Kaggle-dataset folder**, ready to upload as-is: `train.bin`, `val.bin`, `test.bin`, the tokenizer
  (`sp_10000.model`), `train.py`, `evaluate.py`, `attention_analysis.py`, `test_model.py`, the
  updated `model.py`/`config.py`, plus both `config_h.json` (standard) and `config_h_no_pos.json`
  (ablation). ~1.0GB total.

## Step 1 — Upload the Kaggle dataset

**Option A (recommended) — new dataset from the ready-made folder:**
1. On Kaggle: **Create → New Dataset**.
2. Upload the entire contents of `telugu/ablation_no_pos/bonus_telugu/` (all 13 files).
3. Name it `bonus_telugu` (or whatever you like) and create it.
4. Its mount path will be `/kaggle/input/bonus-telugu` (Kaggle slugifies the name — check the
   exact path shown on the dataset page, or the sidebar of a notebook you attach it to) — use that
   as `DATA_DIR` below.

**Option B — add a version to your existing Phase 2 dataset instead:**
You already have a Kaggle Dataset with `train.bin`/`val.bin`/`test.bin`/`train.py`/`evaluate.py`/
`attention_analysis.py`/`model.py`/`config.py`/`config_h.json` (used for the Phase 2 Model H
pretraining run — visible as `/kaggle/input/datasets/pranavisowreddy/model-h-telugu/...` in
`telugu/train/logs.txt`).
1. Open that dataset on Kaggle → **New Version**.
2. Upload the 3 files from `telugu/ablation_no_pos/kaggle_upload/`, replacing the existing
   `model.py` and `config.py` and adding `config_h_no_pos.json` alongside `config_h.json`.
3. Leave everything else as-is and commit the new version.

## Step 2 — Train (new Kaggle Notebook, GPU on)

`train.py`/`evaluate.py`/`attention_analysis.py` all resolve their imports as
`from configs.config import ModelConfig` / `from model.model import TransformerLM`, which only
works if the files sit in the same **nested** `configs/`, `model/`, `train/`, `eval/` layout as the
git repo (this is exactly the code that's graded, unmodified) — a flat copy will fail with
`ModuleNotFoundError: No module named 'configs'`. So the first cell rebuilds that structure from
the flat dataset files before running anything:

**Important:** `/kaggle/working` persists across cell reruns within a session. If you previously ran
an older/flat version of this cell, a stray `model.py`/`config.py`/`train.py` may already be sitting
directly in `/kaggle/working/src` alongside the new `model/`, `configs/`, `train/` subfolders — that
leftover flat `model.py` shadows the `model/` package and causes
`ModuleNotFoundError: No module named 'model.model'; 'model' is not a package`. The cell below
always wipes `/kaggle/working/src` first so it's safe to rerun from a clean slate:

```python
!pip install -q sentencepiece sacrebleu rouge_score nltk tqdm

DATA_DIR = "/kaggle/input/bonus-telugu"  # <-- adjust to your dataset's actual mount path

import shutil, os
SRC = "/kaggle/working/src"
shutil.rmtree(SRC, ignore_errors=True)  # start clean -- no stale flat-layout leftovers
for d in ["configs", "model", "train", "eval"]:
    os.makedirs(f"{SRC}/{d}", exist_ok=True)

shutil.copy(f"{DATA_DIR}/config.py", f"{SRC}/configs/config.py")
shutil.copy(f"{DATA_DIR}/config_h.json", f"{SRC}/configs/config_h.json")
shutil.copy(f"{DATA_DIR}/config_h_no_pos.json", f"{SRC}/configs/config_h_no_pos.json")
shutil.copy(f"{DATA_DIR}/model.py", f"{SRC}/model/model.py")
shutil.copy(f"{DATA_DIR}/train.py", f"{SRC}/train/train.py")
shutil.copy(f"{DATA_DIR}/evaluate.py", f"{SRC}/eval/evaluate.py")
shutil.copy(f"{DATA_DIR}/attention_analysis.py", f"{SRC}/eval/attention_analysis.py")
shutil.copy(f"{DATA_DIR}/test_model.py", f"{SRC}/eval/test_model.py")

%cd /kaggle/working/src
!python train/train.py \
    --config configs/config_h_no_pos.json \
    --data_dir {DATA_DIR} \
    --out_dir /kaggle/working/checkpoint_h_no_pos \
    --batch_size 12 \
    --max_iters 33500 \
    --eval_interval 1000 \
    --save_interval 5000 \
    --learning_rate 6e-4 \
    --warmup_iters 2000 \
    --lr_decay_iters 100000 \
    --min_lr 6e-5 \
    --weight_decay 0.1 \
    --grad_clip 1.0 2>&1 | tee /kaggle/working/logs_h_no_pos.txt
```

**Progress bar:** `train.py` now shows a live `tqdm` bar (step count, %, loss, lr, ETA) so you can
see at a glance that training is actually running, not stalled — useful for an unattended ~11-hour
run. It renders to stderr; the `2>&1` above merges it into the same stream as the step/eval logs
that get piped to `logs_h_no_pos.txt`, so the saved log file will have some progress-bar redraw
lines mixed in with the `step N: ...` lines — that's expected and harmless, just slightly noisier to
read back later (we kept `2>&1` rather than splitting the streams so that a crash traceback, which
also goes to stderr, is guaranteed to land in the saved log too if the run fails partway through and
you're not watching live).

**Why these exact numbers:** they reproduce the standard Model H run's protocol as closely as the
logs let us reconstruct it, so the ablation is a controlled, apples-to-apples comparison. `telugu/train/logs.txt`
shows the learning rate at step 33,000 was `4.7729e-04`, which is exactly what a cosine decay from
`6e-4` (2,000-step warmup, decaying to `6e-5` over 100,000 steps — the `train.py` argparse defaults)
predicts at that step — strong evidence the original run used those same defaults and simply used
whatever checkpoint was best when the ~12-hour Kaggle GPU session ended around step 33,500
(≈ 33,500 × 12 × 1,024 ≈ 412M tokens, consistent with the ~500M-token target).

**Time budget:** at the original run's throughput (~1.2s/step) this is ~11 hours — right at a
single Kaggle session's GPU limit. If your session would time out first, lower `--max_iters` (e.g.
15,000–20,000 is enough to see whether/how the loss plateaus and how generations degrade without
position info); just record the actual step count you used when writing up results, since the
comparison table should note both models' exact step counts if they differ.

## Step 3 — Run the full Phase 2 evaluation suite on the ablated checkpoint

Same notebook, same `/kaggle/working/src` layout from Step 2, after training finishes (still
`%cd /kaggle/working/src`; adjust the tokenizer path if `sp_10000.model` isn't directly under
`DATA_DIR`):

```python
!python eval/evaluate.py \
    --checkpoint /kaggle/working/checkpoint_h_no_pos/ckpt_best.pt \
    --tokenizer {DATA_DIR}/sp_10000.model \
    --data_dir {DATA_DIR} \
    2>&1 | tee /kaggle/working/eval_h_no_pos.txt

!python eval/attention_analysis.py \
    --checkpoint /kaggle/working/checkpoint_h_no_pos/ckpt_best.pt \
    --tokenizer {DATA_DIR}/sp_10000.model \
    --prompt "తెలుగు భాష చాలా అందమైనది" \
    --out_dir /kaggle/working/attention_plots_h_no_pos
```

This reuses `evaluate.py` and `attention_analysis.py` completely unchanged — they already read
`use_pos_emb` from the checkpoint's saved config automatically, so no code changes are needed to
evaluate the ablated model; it produces the same PPL/BPB/BLEU/chrF/ROUGE-L/diversity metrics and
the same entropy/mean-distance/heatmap outputs as the standard Model H evaluation in
`telugu/reports/phase2_report.md`, so the two are directly comparable side by side.

## Step 4 — Bring the results back

Download from the Kaggle notebook's Output tab and drop into this folder:

| Kaggle file | Local destination |
| :--- | :--- |
| `/kaggle/working/checkpoint_h_no_pos/ckpt_best.pt` | `telugu/ablation_no_pos/checkpoints/ckpt_best.pt` (gitignored — upload to the same Google Drive folder as the other checkpoints and add the link to the top-level README) |
| `/kaggle/working/logs_h_no_pos.txt` | `telugu/ablation_no_pos/logs.txt` |
| `/kaggle/working/eval_h_no_pos.txt` | `telugu/ablation_no_pos/eval_results.txt` |
| `/kaggle/working/attention_plots_h_no_pos/` | `telugu/ablation_no_pos/attention_plots/` |

Once these are in place, ask to have the ablation write-up finished — the loss curve plotted
(reusing `train/plot_logs.py`'s approach), a side-by-side metrics table built against
`telugu/reports/phase2_report.md`'s Model H numbers, and the "what breaks without position
information" discussion written up from the actual numbers/heatmaps, to satisfy the bonus
deliverable ("Document the ablation setup, results, and a short explanation of what breaks without
position information").
