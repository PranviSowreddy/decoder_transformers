# Language Models and Agents - Phase 1 & Phase 2

This repository contains the complete implementation (Dataset Construction, Tokenization, Pretraining, and Evaluation) for two target languages as part of the Language Models and Agents project.

**Google Drive Links:**
- [Model H (Telugu) Checkpoints](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgDecwD0Fj4hQ4f_dpXV191aAVloqYDEoiHYrHVpvTpe3ag?e=5duS52)
- [Model L (Nepali) Checkpoints](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgB8fT_Xdhe8Q5bIPJCLicvoAaOFa41uM3bwZXI2fsw5vK4?e=VMZraC)
- [Datasets and Corpora (root folder, all artifacts)](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgDxTZNTMWXZSpXy2WLPoTTiAcs8XLu_SHt149CgrGO0pIA?e=S4vhHQ)

This repository contains the Phase 1 implementation (Dataset Construction & Tokenization) for two target languages as part of the Language Models and Agents project.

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

👉 **[Read the Resource-Level Comparison (Deliverable 8)](nepali/reports/phase2_resource_comparison.md)**

---

## Project Structure

- `telugu/`: Contains the complete Phase 1 and Phase 2 implementation for Telugu (Model H).
- `nepali/`: Contains the complete Phase 1 and Phase 2 implementation for Nepali (Model L).

Both `telugu/` and `nepali/` strictly adhere to the self-contained rubric structure:
- Phase 1 folders: `dataset_collection/`, `dataset_preprocessing/`, `dataset_statistics/`, `vocabulary_files/`, `tokenizer_model/`, `tokenizer_training/`, `data_splits/`
- Phase 2 folders: 
  - `model/` (Transformer architecture)
  - `train/` (Training loops and logs)
  - `eval/` (Evaluation metrics and attention analysis)
  - `configs/` (Hyperparameter JSONs)
  - `checkpoints/` (Pretrained weights)

## Running the Pipelines

### Environment Setup
```bash
pip3 install requests beautifulsoup4 pandas trafilatura datasketch fasttext
pip3 install https://github.com/kpu/kenlm/archive/master.zip
pip3 install -r <pipeline_dir>/requirements.txt
```

*(See the individual reports for detailed instructions on running the cleaning, scraping, and tokenization scripts)*
