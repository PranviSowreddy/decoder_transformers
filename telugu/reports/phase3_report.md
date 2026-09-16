# Phase 3 Report: Reasoning Finetuning, Attention Analysis (Telugu / Model H)

**Checkpoints:**
- Pretrained (Phase 2): `telugu/checkpoints/ckpt_best.pt`
- Finetuned (Phase 3): `telugu/checkpoints/ckpt_finetuned_best.pt`

## 1. Synthetic Reasoning Dataset

`telugu/reasoning/generate_reasoning_data.py` programmatically generates comparative/transitive
reasoning examples in Telugu script — no downloaded reasoning benchmark is used. Three families of
examples are produced, matching the assignment's style ("given heights/ages/prices for two or
three entities, answer comparison questions" and "given A > B and B > C, which is smallest/largest"):

| Type | Premise style | Answer |
| :--- | :--- | :--- |
| `pair_who` | Two entities with a numeric attribute value each | Entity name with the greater/lesser value |
| `pair_relation` | Two entities with a numeric attribute value each | Relation word (ఎక్కువ / తక్కువ / సమానం) |
| `chain_max` / `chain_min` / `chain_direct` | Three entities chained as A > B > C (purely relational, no numbers) | Overall max, overall min, or the direct A-vs-C relation |

Each example is `{"prompt": "<premises><question>\nసమాధానం", "answer": " <answer>"}`. Attributes
cycled over are age, height, weight, and price (4 nouns × 2 comparative directions × 3 example
families ≈ template variety). Every prompt/answer pair is deduplicated exactly (see
`generate_examples`).

**Leakage control (held-out entity names).** 24 names are reserved for train/val
(`TRAIN_NAMES`) and 6 disjoint names are reserved for test only (`TEST_NAMES`, listed in
`reasoning/data/dataset_stats.json`). Every test example's entities come exclusively from names the
model never saw as an answer during finetuning, so test accuracy measures whether the model
generalizes the *reasoning pattern* rather than memorizing name→answer associations.

**Splits:** train 4,000 / val 498 / test 500, roughly evenly spread across the five example types
(see `type_distribution` in `dataset_stats.json`). The generator (`generate_reasoning_data.py`) is
the reproduction script.

### A tokenizer artifact this dataset surfaced

While building the dataset we discovered that the Phase 1 Telugu SentencePiece vocabulary contains
**no digit tokens at all** — every ASCII digit `0`–`9` (and multi-digit numbers built from them)
encodes to `<unk>` (id 1), and so do all ASCII punctuation marks (`.`, `?`, `:`, `,`) and even the
Telugu danda `।`. This is a corpus artifact: the manual+scraped Telugu training corpus was cleaned
aggressively enough that neither bare digit strings nor punctuation survived into the top-10k
Unigram vocabulary. Using raw digits for the numeric premises (`"40"`, `"25"`, ...) would have
silently collapsed every distinct age/height/weight/price value onto the *same* `<unk>` embedding,
destroying the exact signal the comparison task depends on.

**Fix:** `num_to_telugu_words()` spells out every value as Telugu number words (e.g. 165 →
"నూట అరవై ఐదు") instead of digits, and all templates drop punctuation entirely and rely on word
order/clause structure. We verified this empirically: `<unk>` appears in 0/4,998 generated examples
after the fix (it appeared in 4,998/4,998 beforehand). This is itself a relevant Phase 3 finding —
see §4 and the consolidated final report for how it fed into the tokenizer/corpus discussion.

## 2. Finetuning Protocol

`telugu/reasoning/finetune.py`:
- Starts from the Phase 2 pretrained checkpoint (`ckpt_best.pt`); the Phase 1 tokenizer/vocabulary
  is kept fixed (never retrained).
- Reuses `model/model.py` and the causal LM objective unchanged. The only difference from
  pretraining is **which tokens contribute to the loss**: for each example, the target is `-1`
  (the existing `ignore_index` in `TransformerLM.forward`) everywhere except the positions that
  predict the answer tokens and the trailing EOS token, so gradient is only spent on producing the
  answer, not re-deriving the fixed prompt.
- Hyperparameters: AdamW, lr `8e-5`, batch size 32, 15 epochs (1,875 steps), no LR schedule
  (constant), gradient clipping at 1.0. Logged in `telugu/reasoning/logs.txt`.
- Checkpoints (`ckpt_finetuned_last.pt` for resume, `ckpt_finetuned_best.pt` on new best val loss)
  contain model weights, optimizer state, scheduler info, epoch/step, and config — resume-capable
  via `--resume`, identical in spirit to Phase 2 checkpointing.

Validation loss dropped from a zero-shot 6.20 (pretrained model scored against the reasoning-format
val split, i.e. before any finetuning) to a best of **0.349** (epoch 3) and then plateaued/oscillated
in the 0.34–0.41 range through epoch 14, while train loss kept falling to ~0.02–0.05 — a sign of
mild overfitting to the fixed vocabulary of relation words/entity names past a few epochs, though
the best-val checkpoint is what we evaluate below.

## 3. Reasoning Results: Pretrained vs. Finetuned

Exact-match accuracy on the 500-example held-out test set (disjoint entity names):

| Type | Pretrained (zero-shot) | Finetuned |
| :--- | :---: | :---: |
| pair_who (n=179) | 0.0% | 0.0% |
| pair_relation (n=164) | 0.0% | **74.4%** |
| chain_direct (n=61) | 0.0% | 0.0% |
| chain_max (n=46) | 0.0% | 0.0% |
| chain_min (n=50) | 0.0% | **68.0%** |
| **Overall** | **0.0%** | **31.2%** |

(Raw counts in `telugu/reports/reasoning_results.json`; qualitative examples in
`telugu/reports/reasoning_qualitative_examples.json`.)

**Qualitative successes.** On `pair_relation`, the finetuned model correctly compares number-word
magnitudes it never saw in that exact combination, e.g. *"కిరణ్ బరువు నూట పదమూడు కిలోలు, భావన బరువు
నూట పదమూడు కిలోలు ... సమానమా"* → **సమానం** (correctly detects equality), and *"రేఖ వయస్సు అరవై ఏడు
సంవత్సరాలు, సత్య వయస్సు ఇరవై ఒకటి సంవత్సరాలు ... ఎక్కువా"* → **ఎక్కువ** (67 > 21, correct), both using
test-only names. Since pair_relation's answer vocabulary is the fixed closed set
{ఎక్కువ, తక్కువ, సమానం}, 74.4% is far above a majority-class baseline (~40%, since "equal" is only
~20% of examples and the other two classes split the rest), so the model is genuinely comparing the
spelled-out magnitudes, not just guessing.

**Qualitative failures.** `pair_who`, `chain_max`, and `chain_direct` all require the model to
*generate the correct entity's name* as the answer, and all three stay at exactly 0% after
finetuning. Inspecting failures shows a consistent pattern: the model outputs a **frequent
TRAIN-set name** (often "కృష్ణ") regardless of which two test-only entities were actually being
compared, e.g. *"శివ ఎత్తు నూట ఎనిమిది సెంటీమీటర్లు, భావన ఎత్తు నూట యాభై ఎనిమిది సెంటీమీటర్లు ...
ఎవరు"* (correct: భావన, taller) → **కృష్ణ** (a name that never appeared in this example at all). This
shows the model learned the *answer format* (produce a plausible-looking name after "సమాధానం") and
even the *magnitude comparison* (proven by pair_relation), but the small 25M-parameter model,
finetuned on only 4,000 examples, did not learn a generalizing "copy the entity token associated
with the larger value" mechanism (an induction-head-like behavior) that would transfer to entity
names it never produced as a training target — it instead biases toward whichever name token is
most frequent in the finetuning answer distribution.

`chain_min` (68.0%) succeeds despite also requiring a held-out entity name, because its correct
answer (C, the smallest) is always the **most recently mentioned name** immediately before the
question — a positional/recency heuristic that generalizes to any name token, seen or unseen,
without needing true value-tracking. `chain_max` (needs the *first*-mentioned entity, A) and
`chain_direct` (needs to hold two names in mind and compare) cannot be solved by this shortcut and
both stay at 0%.

## 4. Attention Analysis: Pretrained vs. Finetuned (Deliverable 4)

`telugu/eval/compare_finetune_attention.py` reuses the Phase 2 attention toolkit
(`attention_analysis.py`'s entropy/mean-distance functions) on a comparative-reasoning prompt run
through both checkpoints. Heatmaps for layer 0 and layer 5 (early/late), 3 heads each, are in
`telugu/reports/attention_plots_finetune_h/`; the full entropy/distance table is in
`attention_comparison_summary.json`.

| Layer | Entropy (pretrained → finetuned) | Mean distance (pretrained → finetuned) |
| :---: | :---: | :---: |
| 0 (early) | 2.01 → 1.83 | 5.21 → 5.78 |
| 1 | 1.20 → 1.78 | 6.80 → 5.41 |
| 2 | 1.44 → 1.57 | 4.52 → 4.36 |
| 3 | 1.12 → 1.11 | 4.60 → 4.45 |
| 4 | 0.83 → 0.79 | 6.84 → 6.85 |
| 5 (late) | 0.87 → 0.82 | 7.52 → 6.73 |

Layer 0 stays broadly diffuse/local in both checkpoints (high entropy, short-to-medium distance),
consistent with the Phase 2 finding that early layers build local syntactic context. The late layer
(5) is already fairly low-entropy in the *pretrained* model (it had learned some content-based
retrieval from general Telugu text), and finetuning sharpens this further at the individual-head
level: several heads that were moderately diffuse pre-finetuning collapse toward focused,
near-deterministic attention on the specific number-word / name tokens carrying the comparison
(visible in `reasoning_layer5_head0.png`, where post-finetuning attention concentrates on the value
tokens rather than spreading across the whole premise). Middle layers (1–2) show a modest entropy
*increase*, suggesting finetuning redistributed some of what used to be sharp local copying into
slightly broader aggregation across the two compared entities before the late layers specialize.
Overall, finetuning did not restructure attention wholesale — it nudged a subset of existing
content-based heads to specialize further on the comparison-relevant tokens, rather than creating a
qualitatively new local↔long-range split.

## 5. Summary

Finetuning on 4,000 synthetic examples took the model from 0% to 31.2% exact match overall, with a
clean, mechanistically explained split: genuine numeric-comparison reasoning over spelled-out
magnitudes was learned (pair_relation 74.4%, far above the ~40% majority-class baseline), but
generating a correct *held-out* entity name as the answer was not — the model falls back to a
frequent training-set name unless the answer can be produced by a positional/recency shortcut
(chain_min). This is consistent with a 25M-parameter model finetuned briefly on a few thousand
examples not having enough capacity/data to learn a truly generalizing copy-mechanism over rare
tokens, while still being able to learn value comparisons expressed through in-vocabulary lexical
items (number words, relation words). See the top-level `report/final_report.md` for the
cross-language (Model H vs. Model L) comparison.
