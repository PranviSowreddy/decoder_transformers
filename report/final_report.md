# Final Report: Building and Analyzing Monolingual Transformer LMs in Telugu and Nepali

This report consolidates all three phases for **Model H (Telugu, higher-resource)** and
**Model L (Nepali, lower-resource)** — two fully independent decoder-only Transformer LMs
(~25M parameters each, separate data/tokenizer/vocabulary/weights, no shared artifacts) — and
answers the four questions required for Phase 3. Full per-phase detail lives in each language's
`reports/` folder; this document only pulls in the figures needed to answer the questions.

Per-phase reports:
- Telugu: [`telugu/reports/phase1_report.md`](../telugu/reports/phase1_report.md) ·
  [`phase2_report.md`](../telugu/reports/phase2_report.md) ·
  [`phase2_resource_comparison.md`](../telugu/reports/phase2_resource_comparison.md) ·
  [`phase3_report.md`](../telugu/reports/phase3_report.md)
- Nepali: [`nepali/reports/phase1_report.md`](../nepali/reports/phase1_report.md) ·
  [`phase2_report.md`](../nepali/reports/phase2_report.md) ·
  [`phase3_report.md`](../nepali/reports/phase3_report.md)

## 1. How did data scale and quality differ between Model H and Model L?

| | Model H (Telugu) | Model L (Nepali) |
| :--- | :---: | :---: |
| Total training tokens | 545,067,372 | 500,122,640 |
| Manual-collection share | 20.00% | 17.70% |
| Documents | 1,889,214 | 3,360,891 |
| Sources | Curated news/literary sites + `ai4bharat/Sangraha` | Scraped sources + `ai4bharat/Sangraha`, topped up with `allenai/c4` to reach 500M |
| Tokenizer UNK rate (Phase 1) | 0.1389% | 0.1784% |

Both models comfortably reached the ~500M token target, but the *quality* of how that target was
reached differed sharply. Model H's corpus was dominated by curated news/Wikipedia-style sources,
producing a lower UNK rate and (as Phase 2 documented) coherent, domain-appropriate generations.
Model L had to be padded with a loosely-filtered general web corpus (`allenai/c4`) to hit 500M
tokens, and Phase 2 observed Model L memorizing corpus noise (raw English/HTML fragments leaking
into Nepali generations) — a direct consequence of that lower-quality top-up data, not of Nepali
being an inherently "harder" language.

A second, less obvious quality difference only surfaced during Phase 3: **the two Phase 1
tokenizers differ in what character classes they bothered to represent.** The Nepali corpus
contained enough Arabic-numeral and punctuation usage (dates, prices, web text) that its Unigram
vocabulary includes individual digit and punctuation tokens. The more heavily cleaned Telugu corpus
apparently stripped almost all bare digits and ASCII/Devanagari-style punctuation before tokenizer
training, so **every digit 0–9 and every common punctuation mark maps to `<unk>` in the Telugu
tokenizer** — a fact invisible in Phase 1/2 metrics (which never fed the model raw digit strings)
but that would have silently broken any numeric-comparison prompt in Phase 3 had we not caught it
(see §3).

## 2. How do language-modeling and reasoning results compare across the two resource tiers?

**Language modeling (Phase 2, held-out test set):**

| Metric | Model H (Telugu) | Model L (Nepali) |
| :--- | :---: | :---: |
| Test Loss | 4.24 | 3.76 |
| Perplexity (PPL) | 69.48 | 42.92 |
| Bits-Per-Byte (BPB) | 0.546 | 0.567 |
| BLEU-4 (greedy) | 1.74 | 5.72 |
| chrF (greedy) | 15.51 | 16.22 |
| ROUGE-L (greedy) | 0.00 | 6.86 |

(Full BLEU-4/chrF/ROUGE-L sweeps across greedy + temperatures 0.5/1.0/1.5, with generation timing,
are in each language's `phase2_report.md` §4.2. Notably, as temperature rises Model H's chrF *rises*
slightly (15.51 → 18.01) while Model L's *falls* monotonically (16.22 → 13.96) — see §3 below for
why: Model L leans more on memorized high-frequency continuations that randomness disrupts faster.)

Model L's perplexity looks *better*, but BPB — which normalizes for tokenizer differences — shows
Model H compresses the language slightly more effectively (0.546 vs. 0.567). Phase 2 attributed
this to Model L's lower tokenizer fertility rewarding the model for predicting easy, fragmented
subwords rather than genuinely more probable text (see
[`phase2_resource_comparison.md`](../telugu/reports/phase2_resource_comparison.md)).

**Reasoning finetuning (Phase 3, held-out entity names, exact match):** Model H used a simple
constant-LR finetuning protocol over `pairwise`+`transitive` (2-hop) templates. Model L was run
twice: once with that *same* protocol for a controlled comparison ("ML-baseline"), and once with a
more elaborate curriculum protocol (AMP-ready, warmup+cosine LR, template-difficulty-weighted
resampling) over an *expanded* template set that adds `threeway` (harder — 3 values compared
directly, no chain) and `transitive_4hop` (a 4-hop, 5-entity chain) — see
`nepali/reports/phase3_report.md` for the full curriculum config and protocol.

| Type | Model H (Telugu) | Model L — baseline protocol | Model L — curriculum protocol |
| :--- | :---: | :---: | :---: |
| pair_who | 0.0% | 0.0% | 0.0% |
| pair_relation | **74.4%** | 37.3% | 40.6% |
| chain_direct (2-hop) | 0.0% | 0.0% | **45.7%** |
| chain_max (2-hop) | 0.0% | 0.0% | 0.0% |
| chain_min (2-hop) | 68.0% | **88.2%** | 86.5% |
| threeway_max/min | — (n/a) | — (n/a) | 0.0% |
| hop4_direct (4-hop) | — (n/a) | — (n/a) | **100.0%** |
| hop4_max (4-hop) | — (n/a) | — (n/a) | 0.0% |
| hop4_min (4-hop) | — (n/a) | — (n/a) | 85.7% |
| **Overall** | **31.2%** | 24.6% | **30.2%** |

All three runs start at exactly 0% zero-shot (the base LM was never trained to answer a question
after an "Answer:"/"उत्तर:" marker) and all improve substantially after finetuning on a few thousand
synthetic examples — reasoning finetuning transfers regardless of resource tier or protocol. The
*pattern* of what gets learned is remarkably consistent and highly mechanistic rather than
"tier-driven" or even "protocol-driven": every run learns genuine numeric/transitive comparison
wherever the answer is either a small closed-vocabulary word (`pair_relation`) or reachable by
comparing the *textual position* of the entities involved (`chain_min`/`hop4_min` — last-mentioned
entity; `chain_direct`/`hop4_direct` — compare two explicitly-named entities by which appeared
earlier), but **no run, on either language or protocol, ever learns to produce a held-out entity
name as a function of numeric magnitude alone** (`pair_who`, `threeway_max/min`, `chain_max`,
`hop4_max` — the templates whose correct answer is the *first*-mentioned or a value-compared entity
all stay at exactly 0%). Model L's curriculum protocol shows this most cleanly: doubling the chain
length from 2 hops to 4 hops does not make the task harder for the *solvable* sub-types
(`hop4_direct` even reaches 100%, beating 2-hop `chain_direct`'s 45.7%) — accuracy is governed by
*which reasoning shortcut is available*, not by chain length or resource tier.

**Overall picture:** resource tier and training protocol clearly shape *intrinsic* language
modeling quality and how quickly/how far accuracy climbs on the *solvable* reasoning sub-types
(Model L's curriculum protocol recovered non-trivial `chain_direct` performance that its own
baseline protocol — run identically to Model H's — could not), but neither shapes the fundamental
ceiling: with a few thousand templated examples and a 25M-parameter model, every run hits the same
wall on generalizing entity-name generation to unseen names, regardless of corpus, protocol, or
chain length.

## 3. What tokenizer / corpus factors most affected the lower-resource model?

The corpus-quality effects are the ones Phase 2 already identified: Model L's 500M-token target was
only reachable by mixing in a loosely-filtered web corpus, which measurably degraded generation
quality (noise memorization) relative to Model H's more curated sources.

The more surprising Phase 3 finding, however, runs the *other direction*. Building the reasoning
dataset required encoding numeric attribute values (ages, heights, weights, prices), and this
exposed that the **higher-resource** Telugu tokenizer, not the lower-resource Nepali one, was
missing basic digit/punctuation coverage:

```
Telugu:  encode("165") -> ['▁', '<unk>']         (id 1, same as encode("40"), encode("83"), ...)
Nepali:  encode("165") -> ['▁1', '65']           (distinct, in-vocabulary pieces)
```

Every distinct number, fed as raw digits, would have collapsed onto the *same* Telugu `<unk>`
embedding — silently destroying the exact signal a numeric-comparison task depends on. We fixed
this by spelling out Telugu numbers as words (e.g. 165 → "నూట అరవై ఐదు", see
`telugu/reasoning/generate_reasoning_data.py::num_to_telugu_words`) rather than digits, and by
dropping ASCII punctuation from the templates (also `<unk>` in the Telugu vocabulary). This is not
a "lower-resource" tokenizer problem — it is a **corpus-cleaning artifact**: the heavily-curated
Telugu training text apparently had digits/punctuation stripped or normalized away before tokenizer
training, while Nepali's noisier, more web-like corpus retained them. It is a useful reminder that
higher-resource ≠ "more robust vocabulary coverage for every downstream use" — corpus curation
choices can trade away character classes a later task ends up needing.

Once both languages had a representable numeric encoding, `pair_relation` accuracy (74.4% Telugu vs.
37.3% Nepali) suggests the *representation itself* — not just tokenizer robustness — matters:
Telugu's spelled-out number words are lexically distinct tokens a small LM can compare more directly
(closer to comparing two words), whereas Nepali's digit-sequence encoding (`"1","65"` vs. `"1","47"`)
requires the model to perform place-value arithmetic over shared subword fragments, which is harder
for a 25M-parameter model with no special numeric training. Notably, this representation-format gap
is orthogonal to the curriculum-protocol effect on `chain_direct` (§2): Model L's *baseline*
protocol (same recipe as Model H) also scored 0% on `chain_direct`, matching Model H exactly — it
was specifically the curriculum protocol's longer/harder-weighted training on transitive chains that
unlocked 45.7% (and 100% on the 4-hop variant), not anything language-specific. So the two axes are
separable: representation format (number-words vs. digit-sequences) affects `pair_relation`;
training protocol (curriculum vs. constant-LR) affects `chain_direct`.

## 4. What evidence explains the observed differences?

- **Resource-tier evidence (Phase 2):** BPB, generation samples, and qualitative inspection all
  point to *data quality* (curated news/literary text vs. noisy web scrape padding) as the dominant
  factor behind Model L's noise-memorization behavior and Model H's cleaner generations — not raw
  token count, since both hit ~500M tokens.
- **Reasoning-generalization evidence (Phase 3):** the exact-match breakdown by example type is the
  key evidence, and Model L's curriculum run (which added `threeway` and a 4-hop `transitive`
  variant specifically to stress-test this) makes it especially clean. Every example type whose
  answer is a *closed, in-vocabulary word* (`pair_relation`'s relation words) or an entity name
  reachable by comparing *textual position* (`chain_min`/`hop4_min` — last-mentioned;
  `chain_direct`/`hop4_direct` — compare two explicitly-named entities by which appeared earlier,
  reaching 100% on the 4-hop version) scores well after finetuning; every type whose answer requires
  generating a *held-out entity name as a function of numeric magnitude alone*, with no positional
  shortcut available (`pair_who`, `threeway_max/min`, and the *first*-mentioned-entity types
  `chain_max`/`hop4_max`), stays at exactly 0% — for both models, both protocols, and both chain
  lengths. Qualitative inspection (`reasoning_qualitative_examples.json` in each language's
  `reports/`) confirms the mechanism directly: failed examples show the model substituting a
  frequent *train-set* name regardless of which test-set entities were actually being compared —
  evidence of an answer-frequency bias rather than a failure to understand the question.
- **Tokenizer-artifact evidence (Phase 3):** the `<unk>`-collapse test
  (`sp.encode(str(n)) == [id_for_space, unk_id]` for every `n` in the Telugu tokenizer, vs. distinct
  digit pieces in the Nepali tokenizer) is a direct, reproducible measurement, not an inference —
  anyone can re-run it against `telugu/tokenizer_model/sp_10000.model` and
  `nepali/tokenizer_model/sp_10000.model` to confirm.
- **Attention evidence (Phase 3):** pretrained-vs-finetuned entropy/mean-distance tables (in both
  language reports) show finetuning sharpened specific late-layer heads toward the comparison-
  relevant tokens (visible directly in the heatmap images) rather than restructuring attention
  wholesale — consistent with finetuning teaching a narrow answer-formatting/retrieval skill on top
  of an otherwise unchanged pretrained representation, which matches the narrow, mechanistic nature
  of the accuracy gains.

## Reproduction

See the top-level [`README.md`](../README.md) for environment setup, Drive links to all
checkpoints, and the exact commands to regenerate the reasoning datasets, rerun finetuning, and
regenerate the evaluation/attention artifacts referenced above.
