# Phase 3 Report: Reasoning Finetuning, Attention Analysis (Nepali / Model L)

**Checkpoints:**
- Pretrained (Phase 2): `nepali/checkpoints/ckpt_best.pt`
- Finetuned, curriculum protocol (primary Phase 3 result): `nepali/checkpoints/ckpt_finetuned_best.pt`
- Finetuned, baseline protocol (kept for comparison, see §3): `nepali/checkpoints/ckpt_finetuned_best_baseline.pt`

Two finetuning protocols were run for Model L: a **baseline** protocol (identical to Model H's —
constant LR, no curriculum) and a more elaborate **curriculum** protocol (AMP-ready, warmup+cosine
LR schedule, template-difficulty-aware resampling). The curriculum protocol is the primary Phase 3
result reported here; the baseline run is kept as an ablation/comparison point in §3.3.

## 1. Synthetic Reasoning Dataset

`nepali/reasoning/generate_reasoning_data.py` programmatically generates comparative/transitive
reasoning examples in Devanagari (Nepali) script — no downloaded reasoning benchmark is used. It
produces five template families, all in Devanagari script, grouped into four curriculum
**categories**:

| Category | Types | Premise style | Answer |
| :--- | :--- | :--- | :--- |
| `pairwise` | `pair_who`, `pair_relation` | Two entities, each with a numeric attribute value (Arabic numerals) | Entity name with the greater/lesser value, or the relation word (बढी / कम / बराबर) |
| `transitive` | `chain_max`, `chain_min`, `chain_direct` | Three entities chained as A > B > C (purely relational, no numbers) | Overall max, overall min, or the direct A-vs-C relation |
| `threeway` | `threeway_max`, `threeway_min` | Three entities, numeric values given **directly** (no relational chain) | Entity name with the max/min value — harder than `pair_who` since it needs two simultaneous comparisons |
| `transitive_4hop` | `hop4_max`, `hop4_min`, `hop4_direct` | Five entities chained across **four** relational premises (A > B > C > D > E) | Overall max/min, or the relation between two *non-adjacent interior* entities (forces multi-hop chaining) |

`threeway` and `transitive_4hop` are new additions for the curriculum run — the baseline protocol
(and Model H) only had `pairwise` and (2-hop) `transitive`. Example: *"राम को उमेर 40 वर्ष छ। सीता को
उमेर 25 वर्ष छ। यी दुई मध्ये उमेर बढी कसको छ?"* → **राम**. The Nepali tokenizer represents Arabic
digits natively (unlike Model H's — see §1.1), so numeric premises use plain digits directly.

**Leakage control (held-out entity names).** 24 names are reserved for train/val
(`TRAIN_NAMES`) and 6 disjoint names are reserved for test only (`TEST_NAMES`: शोभा, नारायण,
इन्दिरा, देवी, मोहन, केशव — enough for the 5-entity `transitive_4hop` template too). Every test
example's entities come exclusively from names never seen as an answer during finetuning, isolating
pattern generalization from name memorization.

**Splits:** train 4,000 / val 500 / test 500, spread across the four categories (train:
pairwise 1,658, threeway 818, transitive 741, transitive_4hop 783 — see
`reasoning/data/dataset_stats.json`'s `category_distribution`). `generate_reasoning_data.py` is the
reproduction script.

### 1.1 Tokenizer check (contrast with Model H)

Before finetuning we verified the Nepali tokenizer does **not** have the digit-collapse problem
found in the Telugu tokenizer (see the Telugu Phase 3 report and the consolidated final report):
encoding `"165"` yields `['▁1', '65']` and `"147"` yields `['▁1', '47']` — distinct, non-`<unk>`
token sequences — because the Nepali web-scraped corpus contained plenty of Arabic-numeral prices,
dates, and quantities, so the Unigram tokenizer learned digit-level pieces. Punctuation (`।`, `?`,
`,`, `:`) is likewise in-vocabulary. We confirmed 0/5,000 generated examples contain `<unk>`
(max sequence length 56 tokens, well under the 128-token cap used below), so no number-word
rewriting was needed for Nepali.

## 2. Finetuning Protocol (curriculum run)

`nepali/reasoning/finetune.py`, driven entirely by `nepali/reasoning/finetune_config.json`:

- Starts from the Phase 2 pretrained checkpoint (`ckpt_best.pt`); Phase 1 tokenizer/vocabulary kept
  fixed. Same loss-masking scheme as the baseline protocol (cross-entropy only on the answer tokens
  + trailing EOS, target `-1` elsewhere), reusing `model/model.py` unchanged.
- **Optimizer/schedule:** AdamW, lr `2e-5`, weight decay `0.03`, batch size 16, 12 epochs
  (3,000 steps total), linear warmup for `warmup_ratio=0.2` of steps (600 steps) then cosine decay
  to `0.1 × lr`, grad clip 1.0.
- **Mixed precision (`use_amp: true`):** implemented via `torch.autocast` + `GradScaler`, but only
  actually enabled when the device is CUDA — AMP's numerical-stability machinery is CUDA-specific,
  so on this repo's local Apple Silicon (MPS) dev machine it transparently falls back to full
  precision (logged explicitly at run start). On Kaggle's GPU it would engage for real and speed up
  training.
- **Sequence length (`max_seq_len: 128`):** examples are left-truncated to 128 tokens if needed
  (keeps the tail of the prompt — closest to the answer marker — plus the full answer); in practice
  no example in this dataset is anywhere near that long (max 56 tokens), so truncation never
  triggers.
- **Fast per-epoch validation (`slice_eval_max_examples: 300`):** the periodic val-loss check
  subsamples at most 300 of the 500 val examples (seeded, reproducible) instead of scoring all of
  them, for speed.
- **Template-difficulty curriculum (`use_template_rebalancing: true`):** each epoch resamples the
  4,000 training examples *with replacement* using per-category weights that linearly interpolate
  across epochs:
  - `easy_templates = [transitive, transitive_4hop]`: weight 3.0 → 1.0 (epoch 0 → 11)
  - `hard_templates = [pairwise, threeway]`: weight 1.0 → 3.0 (epoch 0 → 11)

  i.e. training starts by emphasizing the templates the model finds easiest (transitive chains,
  solvable via positional shortcuts — see §4) 3× more than the harder ones, then gradually inverts
  that emphasis so the harder pairwise/threeway templates dominate by the final epochs.
- Checkpoints (`ckpt_finetuned_last.pt` for resume, `ckpt_finetuned_best.pt`) contain model weights,
  optimizer state, scheduler info, epoch/step, both the model config and the full run config, and
  are resume-capable via `--resume`.

**Training time:** 15 min 23 s end-to-end for all 12 epochs on this repo's local Apple Silicon
(MPS) machine (AMP inactive, as above; Kaggle's GPU with AMP active should be faster). Validation
loss reached a best of **0.3035** at epoch 7 — notably, right around where the curriculum crosses
over from easy-favored (weights 1.73/2.27 at epoch 7) to hard-favored, rather than at epoch 3 as in
the simpler baseline protocol (see §3.3), consistent with the curriculum deliberately holding the
model on easier templates for longer before shifting emphasis.

## 3. Reasoning Results: Pretrained vs. Finetuned (curriculum protocol)

Exact-match accuracy on the 500-example held-out test set (disjoint entity names):

| Type | Category | Pretrained (zero-shot) | Finetuned (curriculum) |
| :--- | :--- | :---: | :---: |
| pair_who (n=107) | pairwise | 0.0% | 0.0% |
| pair_relation (n=101) | pairwise | 0.0% | 40.6% |
| threeway_max (n=37) | threeway | 0.0% | 0.0% |
| threeway_min (n=41) | threeway | 0.0% | 0.0% |
| chain_max (n=43) | transitive | 0.0% | 0.0% |
| chain_min (n=37) | transitive | 0.0% | **86.5%** |
| chain_direct (n=35) | transitive | 0.0% | 45.7% |
| hop4_max (n=32) | transitive_4hop | 0.0% | 0.0% |
| hop4_min (n=35) | transitive_4hop | 0.0% | **85.7%** |
| hop4_direct (n=32) | transitive_4hop | 0.0% | **100.0%** |
| **Overall** | | **0.0%** | **30.2%** |

(Raw counts in `nepali/reports/reasoning_results.json`; qualitative examples in
`nepali/reports/reasoning_qualitative_examples.json`.)

### 3.1 The "which end of the chain" asymmetry

The most striking, clean pattern in this table: **every `_max` type scores exactly 0%, while every
`_min` and `_direct` type on the same chain scores 40–100%.** This holds for both the 2-hop
(`chain_max` 0% vs. `chain_min` 86.5%, `chain_direct` 45.7%) and 4-hop (`hop4_max` 0% vs. `hop4_min`
85.7%, `hop4_direct` 100.0%) transitive chains. The premises are always stated in the same order
(A > B [> C [> D > E]]):
- **`_min`** asks for the *last*-mentioned entity — solvable by a pure recency/positional shortcut
  ("output whichever name appeared most recently before the question"), which generalizes trivially
  to any unseen entity token.
- **`_direct`** asks about two entities that are both *explicitly named in the question itself*
  (e.g. "B र D मध्ये... कसको छ?") — solvable by comparing the two named candidates' relative
  *position* in the passage (whichever was mentioned earlier in the premises is the larger one),
  which also generalizes to unseen names. `hop4_direct` reaching **100%** — better than the simpler
  2-hop `chain_direct` (45.7%) — suggests this position-comparison mechanism is if anything *more*
  reliable when the two candidates are clearly separated by intervening premises than when they're
  the immediate chain endpoints.
- **`_max`** asks for the *first*-mentioned entity, which requires either counting all the way back
  through every hop or maintaining a longer-range "who came first" memory — and the model cannot do
  this at all, for either chain length, regardless of curriculum weighting.

**`threeway` and `pair_who`** — the two template families whose answer requires picking an entity
name purely from *numeric magnitude comparison*, with no positional/transitive scaffold to lean on —
both stay at exactly 0%, identically to the baseline protocol and to Model H. This is now a very
well-triangulated finding across two languages and two training protocols: **this small model, at
this data scale, can reliably compare stated relations by their textual position, and can compare
numeric magnitudes when the answer is a small closed-vocabulary word (`pair_relation`, 40.6%), but
cannot yet reliably produce a *held-out entity name* as the output of a magnitude comparison.**

**Qualitative example (success, `hop4_direct`):** *"...इन्दिरा को तौल नारायण भन्दा बढी छ। नारायण को
तौल देवी भन्दा बढी छ..."* with a question about two of the interior/non-adjacent names — correctly
resolved even though both entities are from the held-out test-only set.

**Qualitative example (failure, `pair_who`):** the model still substitutes a frequent train-set
name regardless of which two test-set entities are being compared — the same failure mode
documented for the baseline protocol and for Model H.

### 3.2 Did the curriculum actually help?

Answering §3's implicit question — comparing curriculum-protocol overall accuracy (30.2%) against
the baseline protocol (24.6%, see §3.3) shows a real improvement, concentrated almost entirely in
`chain_direct` (0% baseline → 45.7% curriculum) and the newly-added `hop4_*` types (which the
baseline protocol never saw at all). `pair_relation` also improved slightly (37.3% → 40.6%). The
categories that were already at their apparent ceiling (`chain_min`, and the ones stuck at 0%)
stayed roughly where they were — consistent with the curriculum helping the model consolidate the
*transitive/positional* reasoning skill further (more epochs, more chain-heavy templates including
the harder 4-hop variant) without unlocking the fundamentally different capability
(entity-name-from-magnitude) that `pair_who`/`threeway` need.

### 3.3 Baseline protocol (for comparison)

Before the curriculum run, Model L was also finetuned with the same simple, constant-LR protocol
used for Model H (AdamW, lr `8e-5`, batch size 32, 15 epochs, no warmup/decay, no curriculum,
dataset limited to `pairwise`+`transitive` only) — logged in `nepali/reasoning/logs_baseline.txt`,
checkpoint kept at `ckpt_finetuned_best_baseline.pt`. Its best val loss was 0.321 (epoch 3, vs. the
curriculum run's 0.3035 at epoch 7 on a harder, 4-category dataset). Results:

| Type | Pretrained | Finetuned (baseline protocol) |
| :--- | :---: | :---: |
| pair_who (n=167) | 0.0% | 0.0% |
| pair_relation (n=169) | 0.0% | 37.3% |
| chain_direct (n=63) | 0.0% | 0.0% |
| chain_max (n=50) | 0.0% | 0.0% |
| chain_min (n=51) | 0.0% | 88.2% |
| **Overall** | **0.0%** | **24.6%** |

(`chain_min`'s baseline 88.2% vs. curriculum's 86.5% is within noise of each other; the meaningful
deltas are `chain_direct` 0% → 45.7% and the new `hop4_*` categories, discussed in §3.2.)

## 4. Attention Analysis: Pretrained vs. Finetuned (Deliverable 4)

`nepali/eval/compare_finetune_attention.py` reuses the Phase 2 attention toolkit on a
comparative-reasoning prompt (*"राम को उमेर 40 वर्ष छ। सीता को उमेर 25 वर्ष छ। ..."*) run through
the pretrained checkpoint and the curriculum-finetuned checkpoint. Heatmaps for layer 0 and layer 5,
3 heads each, are in `nepali/reports/attention_plots_finetune_l/reasoning_curriculum_layer*.png`;
the full table is in `attention_comparison_summary.json`.

| Layer | Entropy (pretrained → finetuned) | Mean distance (pretrained → finetuned) |
| :---: | :---: | :---: |
| 0 (early) | 2.25 → 2.09 | 7.19 → 7.76 |
| 1 | 1.54 → 1.80 | 8.89 → 8.55 |
| 2 | 1.51 → 1.63 | 7.89 → 7.99 |
| 3 | 1.52 → 1.64 | 5.86 → 5.66 |
| 4 | 1.49 → 1.49 | 5.10 → 5.46 |
| 5 (late) | 1.08 → 1.26 | 9.42 → 9.48 |

The pattern is similar to the baseline-protocol comparison (see the top-level final report):
per-layer entropy/distance shift only modestly on average, with the real changes concentrated in
individual heads rather than uniformly across a layer — e.g. in `reasoning_curriculum_layer5_head0`,
the numeric-value tokens (e.g. "40", "25") sharpen into a clean near-diagonal self-attention pattern
post-finetuning, while the aggregate layer-5 entropy still rises slightly on average (1.08 → 1.26),
meaning other heads in that layer became more diffuse even as this one specialized. This reinforces
the Model H finding: reasoning finetuning nudges a *subset* of existing content-based heads onto the
comparison-relevant tokens rather than restructuring attention wholesale.

## 5. Summary

The curriculum protocol raised Model L's overall exact-match accuracy from 24.6% (baseline
protocol) to **30.2%**, and — crucially — produced a much cleaner mechanistic picture than either
model's earlier results: accuracy is governed almost entirely by *whether the answer can be reached
via textual position* (transitive/positional shortcuts: min-of-chain, direct-comparison-of-named-
entities — both up to 100%) *rather than by chain length* (the 4-hop chain is no harder than the
2-hop one; `hop4_direct` even outperforms `chain_direct`), while any template requiring a *held-out
entity name as a function of numeric magnitude alone* (`pair_who`, `threeway_max/min`) stays at
exactly 0% regardless of protocol, epochs, or curriculum weighting. See the top-level
`report/final_report.md` for the full Model H vs. Model L comparison.
