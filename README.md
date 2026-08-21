# Language Models and Agents - Phase 1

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

👉 **[Read the Full Phase 1 Telugu Report](model_h/phase1_report_telugu.md)**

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

👉 **[Read the Full Phase 1 Nepali Report](model_l/phase1_report_nepali.md)**

---

## Project Structure

- `model_h/`: Contains the complete Phase 1 pipeline and report for Telugu (Model H).
- `model_l/`: Contains the complete Phase 1 pipeline and report for Nepali (Model L).

Both `model_h/` and `model_l/` strictly adhere to the 7-folder rubric structure:
1. `dataset_collection/`: Scraping scripts, OCR pipelines, and raw data text files.
2. `dataset_preprocessing/`: Filtering, deduplication, and cleaning scripts.
3. `dataset_statistics/`: Token/document counts and detailed grading reports.
4. `vocabulary_files/`: Output `.vocab` arrays.
5. `tokenizer_model/`: Output `.model` SentencePiece binaries.
6. `tokenizer_training/`: Tokenizer ablation studies and training scripts.
7. `data_splits/`: 99/0.5/0.5 split scripts and final encoded `uint16` binary `.bin` files.

## Running the Pipelines

### Environment Setup
```bash
pip3 install requests beautifulsoup4 pandas trafilatura datasketch fasttext
pip3 install https://github.com/kpu/kenlm/archive/master.zip
pip3 install -r <pipeline_dir>/requirements.txt
```

*(See the individual reports for detailed instructions on running the cleaning, scraping, and tokenization scripts)*
