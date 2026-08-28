# Nepali Language Model (Model L) — Phase 1 & Phase 2

This folder contains all the work for Phase 1 and Phase 2 of our Large Language Model project. For our lower-resource language (Model L), we chose **Nepali**. Our main goals were to collect a dataset, train a custom tokenizer, implement a Transformer architecture from scratch, and pretrain a 25M parameter language model.

---

## Data & Models

Since the final binary arrays and trained tokenizer models are too large to keep in this repository, you can download them directly from SharePoint:

- **Dataset Splits & Raw Data**:
  - [`cleaned_data`](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgDwI3i73EO3SozMlrX4q4QhAaNx0a6V-CrsgQN4sSA8rSg?e=7Qpb0L)
  - [`FINAL_DATASET`](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgD-LSjkIQaESoHZaYRWHk6wARmoyvPiMiSyAllTcQRtHkM?e=YTs674)
  - [`raw_data`](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgCUpVaG_0inRrGUiVlOihm3AR3g6lLg00j3Vcw404uT0EQ?e=Fp8x7L)
- **Tokenizer Models & Vocab**:
  - [`sp_10000.model`](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQD7uhoidBG_QKyJLCBMwFdKAeQ00N89r26e5_jR9NJ0p3k?e=pkvaj8)
  - [`sp_10000.vocab`](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQCxqae9E6FsQYe0o54H-GRZAcBNnazpXMdzRFMJPIgeZ44?e=uDakOU)
- **Model Checkpoints (Phase 2)**:
  - [`checkpoints/`](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgB8fT_Xdhe8Q5bIPJCLicvoAaOFa41uM3bwZXI2fsw5vK4?e=VMZraC)

---

## What's in this folder?

We've organized the project into seven main parts exactly like Model H:

### 1. `dataset_collection/`
This is where we wrote the scripts to get the data. It includes our Scrapy spiders (`nepali_spider_1` through `4`) which targeted several Nepali news and literature sites to help us hit our manual data quota, alongside our raw extracted text files.

### 2. `dataset_preprocessing/`
Once we had the data, we needed to clean it. These scripts handle Unicode normalization, filtering out non-Nepali text using FastText, and removing duplicates (both exact matches and near-duplicates using LSH). 

### 3. `dataset_statistics/`
Here you'll find `report_nepali.md`, which is our full write-up on how we built the dataset and tokenizer. It covers our language choice, how we maximized our manual data collection (reaching 17.70%), our deduplication stats, and why we chose our vocabulary size.

### 4. `data_splits/`
This folder holds the final datasets that the model will actually train on. It contains the script that splits the final clean data into train, validation, and test sets. It also holds the fully encoded binary arrays (`.bin`). 

### 5. `tokenizer_training/`
This contains the scripts we used to train our SentencePiece Unigram tokenizer (`train_tokenizer.py`) and the script that efficiently turns our text data into binary token IDs (`encode_dataset.py`).

### 6. `vocabulary_files/`
Contains `sp_10000.vocab`, our final 10,000-token vocabulary. 

### 7. `tokenizer_model/`
Contains `sp_10000.model`, the actual trained SentencePiece model file.

---

## Quick Stats
- **Total Tokens**: 500,122,640 (We successfully passed the 500M goal!)
- **Manual Data**: 88,510,000 tokens (17.70% of the dataset — the maximum feasible amount of high-quality manual data available).
- **Vocabulary Size**: 10,000 (We found this size was the best for handling Nepali's morphology, yielding an optimal UNK rate of 0.1784%).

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
