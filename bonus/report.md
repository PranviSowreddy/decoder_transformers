# Bonus Ablation Report: No Positional Embeddings (Model H / Telugu)

## Setup

Same architecture, tokenizer, vocabulary, and corpus as the standard Model H, with exactly one
change: `use_pos_emb: false` in `configs/config_no_pos.json` (see `model/model.py` — when this flag
is off, no `position_embedding` table is even created, and the forward pass feeds the blocks
`token_embedding(x)` alone instead of `token_embedding(x) + position_embedding(pos)`). Parameter
count: 24.02M vs. the standard model's 24.55M (the missing `max_seq_len(1024) × d_model(512)`
position table).

Trained on Kaggle (GPU), same protocol as the standard Model H run: AdamW, lr `6e-4` (2,000-step
warmup, cosine decay to `6e-5` over 100,000 steps), batch size 12, **33,500 steps** (matching the
standard run's step count and token budget, ≈412M tokens) — confirmed via the checkpoint's saved
`iter_num: 33000`/`best_val_loss: 4.409` and `logs_h_no_pos.txt`. Full logs, eval output, and
checkpoint are in this directory (`logs_h_no_pos.txt`, `eval_h_no_pos.txt`, `ckpt_best.pt`).

## Results: standard Model H vs. no-positional-embedding ablation

**Intrinsic metrics (held-out test set):**

| Metric | Standard Model H | No-pos-emb ablation |
| :--- | :---: | :---: |
| Test Loss | 4.24 | 4.42 |
| Perplexity (PPL) | 69.48 | 82.93 |
| Bits-Per-Byte (BPB) | 0.546 | 0.569 |

Removing positional embeddings makes the model measurably worse at next-token prediction across
every intrinsic metric — a ~4% relative increase in loss, ~19% relative increase in perplexity.

**Reference-based generation metrics (greedy + temperatures 0.5/1.0/1.5, 100 samples each):**

| Decoding | Standard BLEU-4/chrF/ROUGE-L | Ablation BLEU-4/chrF/ROUGE-L |
| :--- | :---: | :---: |
| Greedy | 1.74 / 15.51 / 0.00 | 0.51 / 14.04 / 0.00 |
| Temp 0.5 | 1.79 / 16.51 / 0.00 | 1.49 / 16.43 / 0.00 |
| Temp 1.0 | 0.29 / 17.42 / 0.00 | 0.23 / 17.83 / 0.00 |
| Temp 1.5 | 0.04 / 18.01 / 0.00 | 0.06 / 17.64 / 0.00 |

At higher temperatures the two models look similar on these metrics (both are near-random relative
to a single reference at temp 1.0/1.5 regardless of position information — consistent with the
Phase 2 finding that these metrics are not very informative for open-ended generation at all). The
clearest gap is at **greedy decoding**, where the ablation's BLEU-4 is less than a third of the
standard model's (0.51 vs. 1.74) — with no position information greedy decoding degrades faster
into repetitive loops (see qualitative samples below), diverging further from the reference text.

**Diversity/repetition (greedy-adjacent, low-temperature end):**

| Temp | Standard Distinct-1 / Distinct-2 / Repetition | Ablation Distinct-1 / Distinct-2 / Repetition |
| :--- | :---: | :---: |
| 0.5 | 0.096 / 0.140 / 0.860 | 0.046 / 0.064 / **0.937** |
| 1.0 | 0.796 / 0.899 / 0.101 | 0.721 / 0.788 / **0.212** |
| 1.5 | 0.966 / 1.000 / 0.000 | 0.952 / 0.992 / 0.008 |

The ablation is consistently *more* repetitive than the standard model at every temperature,
most sharply at temp 0.5: e.g. the ablated model's temp-0.5 continuation for the prompt "తెలుగు"
degenerates into a tight loop — *"తెలుగు నుంచి తెలుగు రాష్ట్రాల నుంచి తెలుగు రాష్ట్రాల నుంచి తెలుగు
రాష్ట్రాల నుంచి..."* — repeating the same short phrase indefinitely, something the standard model
does noticeably less at the same temperature.

## Attention: what actually breaks

This is the clearest evidence of *why* the model degrades. `attention_analysis.py`'s entropy/mean-
distance summary (`attention_entropy_distance.txt`) shows **mean attention distance stays
below 2 token positions in every single head, in every layer, including the deepest layer (5)** —
e.g. layer 5's eight heads range from 1.06 to 1.89. Compare this to the standard Model H, whose
deeper layers (see `telugu/reports/phase2_report.md` §4.3 and the Phase 3 reasoning-attention
comparison) develop heads with mean distances of 5–9+ positions — genuine long-range, content-based
retrieval. The heatmaps in `attention_layer_5.png` show this directly: even at the
final layer, every head's attention mass sits in a narrow band along the diagonal (each query
attends almost only to itself and the 1-2 tokens immediately before it) — there is no long-range
structure anywhere in the network.

This is exactly what the architecture predicts: self-attention (`softmax(QK^T/√d_k + mask)V`) is
permutation-*equivariant* — it has no built-in notion of "position 3" vs. "position 30", only of
*which other tokens are visible*. The only place absolute position ever entered the model was the
`position_embedding` vector added at the input. Remove it, and two identical tokens at different
positions are represented identically at every layer; the only way attention can still prefer
"nearby" tokens is indirectly, through whatever positional cues survive in the *content* itself
(e.g., short-range co-occurrence statistics learned from training data) — which is a much weaker
and strictly local signal than an explicit position vector. The model compensates by falling back
almost entirely on this local n-gram-like structure (consistent with the higher repetition rate and
the tight diagonal attention bands), and loses the ability to organize genuinely long-range,
content-based retrieval that the standard model's deeper layers rely on — which is precisely why
perplexity/BPB/loss all get measurably worse and low-temperature generation degenerates into
repetitive loops more readily.

## Files in this directory
- `ckpt_best.pt` — the trained ablated checkpoint (33,500 steps; upload to Drive and link in the
  top-level README alongside the other checkpoints)
- `logs_h_no_pos.txt` — full training log (Kaggle)
- `eval_h_no_pos.txt` — original Kaggle-run evaluate.py output (greedy only, older evaluate.py
  version); superseded by the temperature-sweep numbers in this report, regenerated locally against
  the same checkpoint
- `attention_entropy_distance.txt` — per-head entropy/mean-distance table
- `attention_layer_{0,5}.png` — heatmaps referenced above

This same content (plus the ablated model code/config) also lives under
`telugu/ablation_no_pos/` in the main project structure — this `bonus/` folder is the
flat, self-contained copy intended for a separate `bonus` branch.
