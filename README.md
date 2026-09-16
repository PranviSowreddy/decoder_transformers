# Language Models and Agents - Final Submission (Phase 1, 2 & 3)

This repository contains the complete implementation (Dataset Construction, Tokenization, Pretraining, Reasoning Finetuning, and Evaluation) for two target languages as part of the Language Models and Agents project.

**Google Drive Links:**
- [Model H (Telugu) Pretrained Checkpoint (Phase 2, `ckpt_best.pt`)](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgDecwD0Fj4hQ4f_dpXV191aAVloqYDEoiHYrHVpvTpe3ag?e=5duS52)
- [Model L (Nepali) Pretrained Checkpoint (Phase 2, `ckpt_best.pt`)](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgB8fT_Xdhe8Q5bIPJCLicvoAaOFa41uM3bwZXI2fsw5vK4?e=VMZraC)
- [Model H (Telugu) Finetuned Reasoning Checkpoint (Phase 3, `ckpt_finetuned_best.pt`)](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQDu3STolNjQR5q_oC4eBNNQAS8YFT8Zrx07Wovoe_NMatw?e=lCrQ8Z)
- [Model L (Nepali) Finetuned Reasoning Checkpoint (Phase 3, curriculum protocol, `ckpt_finetuned_best.pt`)](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQBObV6dts4zQZ21a3Ns75wZAWEegbjroGKTMWagcE0oJcU?e=PcuQ0i)
- [Bonus: No-Positional-Embeddings Ablation Checkpoint (Model H, `ckpt_best.pt`)](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQDA2qVxeimLSaqvK7SCATb2AS8FhGZGNeg-eO5qZYxTjXA?e=dE3IA1)
- [Datasets and Corpora (root folder, all artifacts)](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgDxTZNTMWXZSpXy2WLPoTTiAcs8XLu_SHt149CgrGO0pIA?e=S4vhHQ)

👉 **[Read the consolidated Final Report (answers the 4 required Phase 3 questions)](report/final_report.md)**

## Models

- **Model H (Higher-Resource):** Telugu (తెలుగు) - Target: 500M tokens
- **Model L (Lower-Resource):** Nepali (नेपाली) - Target: 500M tokens

---

## Model H: Telugu (తెలుగు)

### Overview
Telugu was selected as the higher-resource language. A rigorous data pipeline was constructed to scrape manual data (news portals, literary sites) and combine it with verified online corpora (`ai4bharat/Sangraha`), strictly maintaining a 20% manual to 80% online ratio.

### Corpus Statistics
- **Total Tokens:** 545,067,372 (Post-tokenization)
- **Total Documents:** 1,889,214
- **Sources:** Manual (20.00%), Online (80.00%)

### Tokenizer
- **Type:** SentencePiece Unigram
- **Vocabulary Size:** 10,000
- **UNK Rate:** 0.1389%

### Data Splits & Encoding
The 500M+ token corpus was split (99% Train, 0.5% Validation, 0.5% Test) and encoded into `uint16` binary format (`train.bin`, `val.bin`, `test.bin`) for efficient GPU training.

👉 **[Read the Full Phase 1 Telugu Report](telugu/reports/phase1_report.md)**
👉 **[Read the Full Phase 2 Telugu Report](telugu/reports/phase2_report.md)**
👉 **[Read the Full Phase 3 Telugu Report](telugu/reports/phase3_report.md)**

---

## Model L: Nepali (नेपाली)

### Overview
Nepali was selected as the lower-resource language. We deployed a scalable pipeline to collect, clean, and tokenize all available high-quality Nepali text. 

### Corpus Statistics
- **Total Tokens:** 500,122,640
- **Total Documents:** 3,360,891
- **Overview:** We successfully hit the 500M token target by ingesting 100% of available manual text, exhausting the largest online corpus (`ai4bharat/Sangraha`), and bridging the remaining shortfall using `allenai/c4`.
- **Sources:** Manual (17.70%), Online (82.30%)

### Tokenizer
- **Type:** SentencePiece Unigram
- **Vocabulary Size:** 10,000
- **UNK Rate:** 0.1784%

### Data Splits & Encoding
The dataset was split (99% Train, 0.5% Validation, 0.5% Test) and encoded into `uint16` binary format (`train.bin`, `val.bin`, `test.bin`).

👉 **[Read the Full Phase 1 Nepali Report](nepali/reports/phase1_report.md)**
👉 **[Read the Full Phase 2 Nepali Report](nepali/reports/phase2_report.md)**
👉 **[Read the Full Phase 3 Nepali Report](nepali/reports/phase3_report.md)**

👉 **[Read the Resource-Level Comparison (Deliverable 8)](nepali/reports/phase2_resource_comparison.md)**

---

## Phase 3: Reasoning Finetuning & Attention Analysis

Each pretrained model was independently finetuned on its own **synthetic comparative/transitive
reasoning dataset** (generated programmatically, not downloaded — held-out entity names between
train/val and test), starting from its Phase 2 checkpoint with the Phase 1 tokenizer kept fixed.

| | Model H (Telugu) | Model L (Nepali, baseline protocol) | Model L (Nepali, curriculum protocol) |
| :--- | :---: | :---: | :---: |
| Reasoning train / val / test | 4,000 / 498 / 500 | 4,000 / 498 / 500 | 4,000 / 500 / 500 |
| Template categories | pairwise, transitive | pairwise, transitive | + threeway, transitive_4hop |
| Zero-shot exact match | 0.0% | 0.0% | 0.0% |
| Finetuned exact match (overall) | 31.2% | 24.6% | **30.2%** |

Model L was finetuned twice: once with the same simple constant-LR protocol as Model H (for a
controlled comparison), and once with a more elaborate curriculum protocol (AMP-ready, warmup+cosine
LR, template-difficulty-weighted resampling) over an expanded template set — see
[`nepali/reports/phase3_report.md`](nepali/reports/phase3_report.md) for the full config/results and
its "which end of the chain" finding: accuracy depends entirely on whether the answer is reachable
via *textual position* (up to 100% on a 4-hop chain) vs. requiring an entity name purely from
*numeric magnitude* (0%, regardless of chain length, language, or protocol).

Building the Telugu reasoning data also surfaced a Phase 1 tokenizer artifact: the Telugu
SentencePiece vocabulary has **no digit or punctuation tokens at all** (every ASCII digit maps to
`<unk>`), which would have silently broken any numeric-comparison prompt. We fixed this by spelling
Telugu numbers out as words instead of digits — see
[`telugu/reports/phase3_report.md`](telugu/reports/phase3_report.md) §1.1 and the
[consolidated final report](report/final_report.md) §3 for the full discussion.

👉 **[Read the consolidated Final Report](report/final_report.md)** — answers the 4 required Phase 3 questions (data scale/quality, LM vs. reasoning results across tiers, tokenizer/corpus factors, and the supporting evidence).

## Project Structure

- `telugu/`: Contains the complete Phase 1, Phase 2, and Phase 3 implementation for Telugu (Model H).
- `nepali/`: Contains the complete Phase 1, Phase 2, and Phase 3 implementation for Nepali (Model L).
- `report/`: Consolidated final report answering the Phase 3 questions.

Both `telugu/` and `nepali/` strictly adhere to the self-contained rubric structure:
- Phase 1 folders: `dataset_collection/`, `dataset_preprocessing/`, `dataset_statistics/`, `vocabulary_files/`, `tokenizer_model/`, `tokenizer_training/`, `data_splits/`
- Phase 2 folders: 
  - `model/` (Transformer architecture)
  - `train/` (Training loops and logs)
  - `eval/` (Evaluation metrics and attention analysis)
  - `configs/` (Hyperparameter JSONs)
  - `checkpoints/` (Pretrained + finetuned weights)
- Phase 3 folders:
  - `reasoning/` (synthetic dataset generator + data, finetuning script, reasoning evaluation, finetuning logs)
  - `eval/compare_finetune_attention.py` (pretrained-vs-finetuned attention comparison, reuses the Phase 2 attention toolkit)
  - `reports/phase3_report.md`, `reports/reasoning_results.json`, `reports/attention_plots_finetune_{h,l}/`

## Running the Pipelines

### Environment Setup
```bash
pip3 install requests beautifulsoup4 pandas trafilatura datasketch fasttext
pip3 install https://github.com/kpu/kenlm/archive/master.zip
pip3 install -r <pipeline_dir>/requirements.txt
pip3 install torch sentencepiece sacrebleu rouge_score nltk matplotlib seaborn numpy
```

*(See the individual Phase 1/2 reports for detailed instructions on running the cleaning, scraping, and tokenization scripts)*

### Phase 3: Reproducing reasoning finetuning

**Model H (Telugu):**
```bash
cd telugu/reasoning
python3 generate_reasoning_data.py          # regenerate the synthetic train/val/test splits
python3 finetune.py --epochs 15 --batch_size 32 --learning_rate 8e-5   # resume with --resume <ckpt>
python3 evaluate_reasoning.py               # pretrained vs. finetuned exact-match accuracy
cd ../eval
python3 compare_finetune_attention.py       # pretrained vs. finetuned attention heatmaps/entropy/distance
```

**Model L (Nepali) — curriculum protocol (primary Phase 3 result):**
```bash
cd nepali/reasoning
python3 generate_reasoning_data.py          # regenerate the synthetic train/val/test splits (now 4 template categories)
python3 finetune.py                         # reads nepali/reasoning/finetune_config.json by default; --run_config <path> to override, --resume <ckpt> to resume
python3 evaluate_reasoning.py               # pretrained vs. finetuned exact-match accuracy
cd ../eval
python3 compare_finetune_attention.py --tag reasoning_curriculum
```
Model L was also run once with Model H's simpler constant-LR protocol (`--epochs 15 --batch_size 32
--learning_rate 8e-5`, same CLI as Telugu above) as a controlled-comparison baseline — see
`nepali/reports/phase3_report.md` §3.3 and `nepali/reasoning/logs_baseline.txt`.

## Bonus: No-Positional-Embeddings Ablation (Model H / Telugu)

`model/model.py` supports a `use_pos_emb: false` config flag that removes positional embeddings
entirely (24.02M params vs. the standard 24.55M) while reusing every other component unchanged.
Trained on Kaggle for the same 33,500 steps as the standard Model H run, then evaluated with the
full Phase 2 suite (PPL/BPB, BLEU/chrF/ROUGE-L across greedy + 3 temperatures, diversity, attention
heatmaps/entropy/distance):

| Metric | Standard Model H | No-pos-emb ablation |
| :--- | :---: | :---: |
| Test Loss / PPL / BPB | 4.24 / 69.48 / 0.546 | 4.42 / 82.93 / 0.569 |
| Greedy BLEU-4 | 1.74 | 0.51 |
| Mean attention distance, deepest layer | up to ~7-9 (long-range heads) | **≤1.9 in every head** |

Removing positional embeddings measurably hurts every intrinsic metric and collapses attention into
purely local (≤2-token) patterns at *every* layer, including the deepest one — the model loses the
long-range, content-based retrieval the standard model's deep layers rely on. Full write-up, logs,
and heatmaps: [`telugu/ablation_no_pos/report.md`](telugu/ablation_no_pos/report.md).

**Drive link:** [No-positional-embeddings ablation checkpoint (Model H, `ckpt_best.pt`, 33,000 steps)](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQDA2qVxeimLSaqvK7SCATb2AS8FhGZGNeg-eO5qZYxTjXA?e=dE3IA1)
