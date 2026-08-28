# Telugu Language Model (Model H) — Phase 1 & Phase 2

This folder contains all the work for Phase 1 and Phase 2 of our Large Language Model project. For our higher-resource language (Model H), we chose **Telugu**. Our main goals were to collect a high-quality dataset, train a custom tokenizer, implement a Transformer architecture from scratch, and pretrain a 25M parameter language model.

---

## Data & Models

Since the final binary arrays and trained tokenizer models are too large to keep in this repository, you can download them directly from SharePoint:

- **Dataset Splits & Raw Data**:
  - [`CLEANED_DATA`](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgB6yp4ulF9iQIzg2BTEV2fsAVChZBX6goLUc8OBC7eM3M4?e=frenbF)
  - [`FINAL_DATA`](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgA84d2eawRVSYvflZfkwmxcAffKg20iwr4TGLkt2vN8DDQ?e=05oLX7)
  - [`raw_data`](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgCuOIcyUCcXS7vvfXjfLOi_AaYsENggh5cYf_yVgrR-QHc?e=zgS7vy)
- **Tokenizer Models & Vocab**:
  - [`sp_10000.model`](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQDcXKyQh_4vQZ_gDzczZ3ZHAYMtgAnDzWVCfRX9ivC3xFw?e=FYcxZd)
  - [`sp_10000.vocab`](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQARVuM6FmEiRpGuXrV163fkAbvQvvoM074NzjpZJbRVGOk?e=AcuztY)

*(To reproduce the environment, place the downloaded dataset files in `data_splits/` and the tokenizer models in `vocabulary_files/` & `tokenizer_model/`)*

---

## What's in this folder?

We've organized the project into seven main parts:

### 1. `dataset_collection/`
This is where we wrote the scripts to actually get the data. It includes our Scrapy spiders (which scraped news and literature sites) and `ocr_pdfs.py`, a script we wrote using EasyOCR to extract high-quality text from offline Telugu PDFs to hit our manual data quota.

### 2. `dataset_preprocessing/`
Once we had the data, we needed to clean it. These scripts handle Unicode normalization, filtering out non-Telugu text using FastText, and removing duplicates (both exact matches and near-duplicates using LSH). This folder also contains the script that splits the final clean data into train, validation, and test sets.

### 3. `dataset_statistics/`
Here you'll find `report_telugu.md`, which is our full write-up on how we built the dataset and tokenizer. It covers our language choice, how we hit the 20% manual data requirement, our deduplication stats, and why we chose our vocabulary size.

### 4. `data_splits/`
This folder holds the final datasets that the model will actually train on. It contains the raw text splits (`.jsonl`) and the fully encoded binary arrays (`.bin`). 

### 5. `tokenizer_training/`
This contains the scripts we used to train our SentencePiece Unigram tokenizer (`train_tokenizer.py`) and the script that efficiently turns our text data into binary token IDs (`encode_dataset.py`).

### 6. `vocabulary_files/`
Contains `sp_10000.vocab`, our final 10,000-token vocabulary. 

### 7. `tokenizer_model/`
Contains `sp_10000.model`, the actual trained SentencePiece model file.

---

## Quick Stats
- **Total Tokens**: 545,067,372 (We successfully passed the 500M goal!)
- **Manual Data**: 100,000,027 tokens (Exactly 20.00% of the dataset)
- **Vocabulary Size**: 10,000 (We found this size was the best for handling Telugu's complex morphology, yielding a highly optimal UNK rate of 0.1389%)

---

## How to run the encoder

If you want to run the dataset encoder yourself:

1. Download the `.jsonl` files and put them in `data_splits/`.
2. Download `sp_10000.model` and put it in `tokenizer_model/`.
3. Run the following commands:

```bash
cd tokenizer_training/
python3 encode_dataset.py --data_dir ../data_splits --sp_model ../tokenizer_model/sp_10000.model
```

---

## Reports

All detailed write-ups, metric evaluations, loss curves, and attention heatmaps can be found in the `reports/` directory:
- **[Phase 1 Report: Dataset & Tokenization](reports/phase1_report.md)**
- **[Phase 2 Report: Pretraining & Evaluation](reports/phase2_report.md)**
- **[Phase 2: Resource-Level Comparison](reports/phase2_resource_comparison.md)**
