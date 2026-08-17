# Telugu (Model H) — Phase 1

This directory contains all Phase 1 artifacts for the **higher-resource Telugu language model**.

## Directory Structure

```
telugu/
├── data/
│   ├── train.jsonl       # 1,670,110 documents (99%)
│   ├── val.jsonl         #     8,334 documents (0.5%)
│   └── test.jsonl        #     8,537 documents (0.5%)
├── tokenizer/
│   ├── sp_16000.model    # SentencePiece Unigram model (optimal)
│   └── sp_16000.vocab    # Vocabulary file (16,000 entries)
├── scripts/
│   ├── collect/          # Scrapy web scraping pipeline
│   │   ├── scrapy.cfg
│   │   └── telugu_spider/
│   │       └── spiders/spider.py
│   ├── clean/            # Corpus cleaning and corpus construction
│   │   ├── clean_corpus.py
│   │   ├── build_final_corpus.py
│   │   ├── create_splits.py
│   │   └── requirements.txt
│   └── tokenizer/
│       └── train_tokenizer.py
```

## Large Artifacts (Google Drive)

The full `final_corpus.jsonl` (2.4 GB, 500M tokens) is too large for git.
> **Google Drive Link for raw data**: 
https://drive.google.com/drive/folders/1ltdcNememytjP4qDvByxtFGasXIzYcQH?usp=sharing
> **Google Drive Link for processed data**: 
https://drive.google.com/drive/folders/19D8KjJC9N1UfwQR481FKhb-kJH69raw-?usp=sharing





## Corpus Statistics

| Metric | Value |
|--------|-------|
| Total Tokens | 500,000,958 |
| Total Documents | 1,686,981 |
| Manual Tokens | 100,000,136 (20.00%) |
| Online Tokens | 400,000,822 (80.00%) |
| Exact Duplicates Removed (Online) | 1 |
| Near Duplicates Removed (Online) | 876 |

## Tokenizer Statistics

| Metric | Value |
|--------|-------|
| Algorithm | SentencePiece Unigram |
| Vocabulary Size | 16,000 |
| Avg Characters per Token | 4.40 |
| UNK Rate (held-out) | 0.125% |
| Total Test Tokens | 2,925,619 |
| Unknown Tokens | 3,657 |

## How to Reproduce

### 1. Collect raw data
```bash
cd scripts/collect
pip install scrapy
scrapy crawl telugu_spider
```

### 2. Clean and build the final corpus
```bash
cd scripts/clean
pip install -r requirements.txt

# Clean each individual source file
python3 clean_corpus.py --input <raw>.txt --output <cleaned>.txt \
    --fasttext_model lid.176.bin --kenlm_model m_telugu.model

# Build the combined 500M token corpus (80:20 split)
python3 build_final_corpus.py \
    --output ../../data/final_corpus.jsonl \
    --sp_model m_telugu.model \
    --target_total_tokens 500000000 \
    --manual_ratio 0.2

# Create train/val/test splits
python3 create_splits.py
```

### 3. Train the tokenizer
```bash
cd scripts/tokenizer
python3 train_tokenizer.py
# Output: ../../tokenizer/sp_16000.model and sp_16000.vocab
```
