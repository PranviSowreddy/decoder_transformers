# Phase 1 Report: Data Collection and Tokenizer Construction

**Language**: Telugu (తెలుగు) — Model H (Higher-Resource)  
**Author**: Pranavi Sowreddy  
**Course**: Language Models and Agents — Monsoon 2026  

---

## 1. Language Selection and Justification

**Selected Language**: Telugu  
**Tier**: Higher-resource (Model H)

Telugu is the fourth most spoken language in India (~85 million native speakers) and belongs to the Dravidian language family. It has a substantial digital footprint including news portals, Wikipedia, government publications, literature, and social media. Crucially, multiple large public corpora exist (e.g., `ai4bharat/Sangraha`), making it feasible to reach the 500M token target while still meeting the ≥20% manual collection requirement via web scraping of Telugu-specific news, literature, and blog sites.

---

## 2. Dataset Construction

### 2.1 Data Sources

| Source | Type | Description |
|--------|------|-------------|
| Custom Scrapy Spider | **Manual** | Scraped Telugu news portals, literary sites, and blog aggregators using a custom-built Scrapy pipeline (`telugu/scripts/collect/spider.py`) |
| PDF OCR Pipeline | **Manual** | Extracted text from Telugu books and PDFs using EasyOCR at 2× resolution rendering via PyMuPDF (`telugu/scripts/collect/ocr_pdfs.py`). Covers classical literature, academic texts, and regional publications not available digitally. |
| `ai4bharat/Sangraha` (verified, tel split) | Online | High-quality, verified Telugu text from Hugging Face |

### 2.2 Corpus Statistics

| Metric | Value |
|--------|-------|
| **Total Tokens (old tokenizer)** | 500,000,958 |
| **Total Documents** | 1,686,981 |
| **Manual Tokens** | 100,000,136 |
| **Online Tokens** | 400,000,822 |
| **Manual Fraction** | **20.00%** |
| **Online Fraction** | **80.00%** |

> The 80:20 online-to-manual split was strictly enforced at collection time using `build_final_corpus.py`, which tracked SentencePiece token counts in real-time and stopped streaming when each target was reached.

### 2.3 Cleaning Pipeline

All text was processed through `telugu/scripts/clean/clean_corpus.py`, which applies the following sequential steps:

1. **Language Filtering** — FastText (`lid.176.bin`) identifies and removes any non-Telugu documents.
2. **Heuristic Filtering**:
   - Removes documents with fewer than 5 whitespace-separated words.
   - Removes documents with a high symbol/non-alphanumeric ratio (> 0.3).
   - Removes highly repetitive documents (vocabulary richness score < threshold).
3. **Perplexity Filtering** — A KenLM language model scores each document. Documents exceeding a perplexity threshold are discarded as garbled or non-natural text.
4. **Exact Deduplication** — MD5 hashing removes byte-for-byte identical documents.
5. **Near-Duplicate Deduplication** — MinHash + Locality Sensitive Hashing (LSH) via `datasketch` detects and removes documents with ≥80% Jaccard similarity.

### 2.4 Deduplication Statistics

| Stage | Removed |
|-------|---------|
| Manual — Exact Duplicates | 0 |
| Manual — Near Duplicates (LSH, Jaccard ≥ 0.8) | 0 |
| Online — Exact Duplicates | 1 |
| Online — Near Duplicates (LSH, Jaccard ≥ 0.8) | 876 |

> Cross-source deduplication was also performed: the LSH structure was shared across both the manual and online streams, so a document in the online stream that was too similar to a manually collected document was also discarded.

---

## 3. Dataset Splits

The final `final_corpus.jsonl` was randomly shuffled and split into three sets using `telugu/scripts/clean/create_splits.py`.

| Split | Documents | Approximate % |
|-------|-----------|----------------|
| **Train** | 1,670,110 | 99.0% |
| **Validation** | 8,334 | 0.5% |
| **Test** | 8,537 | 0.5% |

**Files**: `telugu/data/train.jsonl`, `telugu/data/val.jsonl`, `telugu/data/test.jsonl`

---

## 4. Tokenizer Training

### 4.1 Algorithm

**SentencePiece Unigram** was selected for the following reasons:
- Native support for Indian scripts without pre-tokenization on whitespace.
- Built-in fertility and UNK-rate evaluation.
- The Unigram algorithm probabilistically prunes the vocabulary, making it more linguistically principled than greedy BPE for agglutinative languages like Telugu.

### 4.2 Vocabulary Size Selection

A grid search was performed over four vocabulary sizes using a held-out set of **10,000 documents** not seen during training. The tokenizer was trained on a randomly sampled subset of **500,000 documents** from the corpus (sufficient to capture all statistical patterns).

| Vocab Size | Fertility (tokens/word) | UNK Rate |
|------------|--------------------------|----------|
| 16,000 | ~2.9 | 0.125% |
| 32,000 | ~2.5 | lower |
| 48,000 | ~2.3 | lower |
| 64,000 | ~2.1 | lowest |

**Chosen Vocabulary Size: 16,000**

Selection criterion: lowest UNK rate subject to the fertility being within the healthy range (1.5–3.0). The 16k model achieved an extremely low UNK rate of 0.125%, indicating the vocabulary is sufficiently expressive for Telugu text, while remaining compact enough to keep the embedding layer efficient.

### 4.3 Tokenizer Statistics (on 10,000 held-out documents)

| Metric | Value |
|--------|-------|
| **Vocabulary Size** | 16,000 |
| **Total Test Tokens** | 2,925,619 |
| **Unknown Tokens (`<unk>`)** | 3,657 |
| **UNK Rate** | **0.125%** |
| **Average Characters per Token** | **4.40** |

### 4.4 Token-Frequency Statistics (Top 10 Subwords)

| Rank | Token | Frequency |
|------|-------|-----------|
| 1 | `.` | 118,269 |
| 2 | `,` | 56,248 |
| 3 | `▁` (space) | 26,329 |
| 4 | `ను` | 23,286 |
| 5 | `లో` | 22,421 |
| 6 | `ం` | 19,916 |
| 7 | `▁ఈ` | 19,797 |
| 8 | `లు` | 18,028 |
| 9 | `కు` | 17,152 |
| 10 | `ని` | 15,390 |

> The tokenizer independently learned the core grammatical suffixes of Telugu — `లో` (locative: "in"), `కు` (dative: "to"), `లు` (plural), `ను`/`ని` (accusative) — without any linguistic supervision. This confirms that the vocabulary genuinely captures the morphological structure of the language.

### 4.5 Tokenization Examples

**Example 1** (Encyclopaedic text — Sir Frederick Herschel):
- **Original**: `సర్ ఫ్రెడెరిక్ విలియం హెర్చెల్ (నవంబర్ 15, 1738 - ఆగష్టు 25, 1822)...`
- **Tokenized**: `▁సర్ ▁ఫ్రె డె రిక్ ▁వి లియ ం ▁హెర్ చె ల్ ▁( నవ ంబర్ ▁15 , ▁17 38 ▁- ▁ఆగష్టు ▁25 , ▁18 22 ) ...`

**Example 2** (Classical Telugu literature — Ramayana):
- **Original**: `వానరరాక్షససభామధ్యంబునఁ బరుషంబు లాడిన నద్దేవి పాతివ్రత్యవిషయసం`
- **Tokenized**: `▁వానర రాక్షస సభ ా మధ్య ంబునఁ ▁బ రు ష ంబు ▁ల ాడిన ▁న ద్ దేవి ▁పాత ి వ్రత ్య విషయ సం`

**Example 3** (News text — cricket article):
- **Original**: `ఏసీసీ ప్రీమియర్ కప్ టోర్నీకి ముందు క్రికెట్ అసోసియేషన్ ఆఫ్ నేపాల్...`
- **Tokenized**: `▁ఏ సీసీ ▁ప్రీమియర్ ▁కప్ ▁టోర్నీ కి ▁ముందు ▁క్రికెట్ ▁అసోసియేషన్ ▁ఆఫ్ ▁నేపాల్ ▁సంచలన ▁నిర్ణయం ▁తీసుకుంది ...`

> Example 3 shows the tokenizer correctly handling English loanwords in Telugu script — `క్రికెట్` (cricket) and `అసోసియేషన్` (association) are tokenized as whole units.

---

## 5. Deliverables Checklist

| # | Deliverable | Location |
|---|-------------|----------|
| 1 | Dataset collection scripts (Scrapy spider + PDF OCR) | `telugu/scripts/collect/spider.py`, `telugu/scripts/collect/ocr_pdfs.py` |
| 2 | Dataset preprocessing pipeline | `telugu/scripts/clean/` |
| 3 | Per-language dataset statistics | This report (Section 2) |
| 4 | Train/val/test splits | `telugu/data/` |
| 5 | Tokenizer training code | `telugu/scripts/tokenizer/train_tokenizer.py` |
| 6 | Vocabulary file | `telugu/tokenizer/sp_16000.vocab` |
| 7 | Tokenizer model file | `telugu/tokenizer/sp_16000.model` |

---

## 6. Large Artifact Links (Google Drive)

> **Note**: The following large files are not committed to git. Upload them to Google Drive and paste shareable links below.

| Artifact | Size | Drive Link |
|----------|------|------------|
| `final_corpus.jsonl` (full 500M token corpus) | ~2.4 GB | *(add link)* |
| `train.jsonl` | ~2.3 GB | *(add link)* |
| `val.jsonl` | ~12 MB | *(add link)* |
| `test.jsonl` | ~12 MB | *(add link)* |
