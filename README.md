[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/Q6gOCxoh)


pip install trafilatura

sowreddypranavi@Sowreddys-MacBook-Air individual-project-PranviSowreddy % pip3 install requests beautifulsoup4 pandas

## Data Cleaning Pipeline

The collected Telugu dataset was processed and cleaned using a Python pipeline (`data_cleaning/clean_corpus.py`). The cleaning process performs the following steps:

1. **Language Filtering**: Removes any documents that are not identified as Telugu, utilizing FastText (`lid.176.bin`).
2. **Rules & Heuristics**: Filters out documents based on:
   - Length (removes documents that are too short < 5 words or unusually long).
   - Symbol ratio (removes documents with too many non-alphanumeric characters).
   - Repetition (removes documents with highly repetitive vocabulary).
3. **Perplexity Scorer**: Evaluates the linguistic quality of the text using a KenLM Language Model (`m_telugu.model`), discarding "surprising" or garbled text with high perplexity.
4. **Deduplication**: 
   - **Exact Match**: Uses MD5 hashing to remove entirely identical documents.
   - **Near-Duplicate/Sub-document**: Uses MinHash and Locality Sensitive Hashing (LSH) via `datasketch` to detect and remove documents with high Jaccard similarity (default 80% similarity threshold).

### Running the Data Cleaning Script

Ensure your raw corpus and models (`telugu_corpus.txt`, `lid.176.bin`, `m_telugu.model`) are placed inside the `data_cleaning` directory.

```bash
cd data_cleaning
pip3 install -r requirements.txt
pip3 install https://github.com/kpu/kenlm/archive/master.zip

python3 clean_corpus.py \
    --input telugu_corpus.txt \
    --output telugu_corpus_cleaned.txt \
    --fasttext_model lid.176.bin \
    --kenlm_model m_telugu.model
```



================ FINAL CORPUS STATISTICS ================
Size:
- Total Tokens: 500,000,958
- Total Documents: 1,686,981

Sources:
- Manual Tokens: 100,000,136 (from 888,865 docs)
- Online Tokens: 400,000,822 (from 798,116 docs)

Cleaning Steps (Deduplication):
- Manual Exact Duplicates removed: 0
- Manual Near Duplicates removed:  0
- Online Exact Duplicates removed: 1
- Online Near Duplicates removed:  876

Manual Fraction:
- 20.00% (Online: 80.00%)
=========================================================

## Tokenizer Training

A custom SentencePiece (Unigram) tokenizer was trained from scratch exclusively on the Telugu corpus to ensure optimal subword boundaries and minimal unknown tokens.

### 1. Optimal Vocabulary Size
A grid search was performed over vocabulary sizes (16k, 32k, 48k, 64k) using a held-out test set of 10,000 documents. 
- **Chosen Vocabulary Size**: 16000
- **Selection Criteria**: This size achieved a robust balance between fertility and `<unk>` rate.

### 2. Unknown-Token Statistics
- **Total Test Tokens**: 2,925,619
- **Unknown Tokens (`<unk>`)**: 3,657
- **UNK Rate**: 0.12500%

### 3. General Statistics
- **Average Characters per Token**: 4.40

### 4. Token-Frequency Statistics (Top 10)
The most frequently occurring subwords in the held-out test set are:
1. `.` (Freq: 118,269)
2. `,` (Freq: 56,248)
3. `▁` (Freq: 26,329)
4. `ను` (Freq: 23,286)
5. `లో` (Freq: 22,421)
6. `ం` (Freq: 19,916)
7. `▁ఈ` (Freq: 19,797)
8. `లు` (Freq: 18,028)
9. `కు` (Freq: 17,152)
10. `ని` (Freq: 15,390)

### 5. Tokenization Examples

**Example 1:**
- **Original**: సర్ ఫ్రెడెరిక్ విలియం హెర్చెల్ (నవంబర్ 15, 1738 - ఆగష్టు 25, 1822) (ఆంగ్లంః William Herschel) ఖగోళ శాస్త్రవేత్త. ఈయన ఆధునిక పరికరాలు లేని కాలంలోనే అంత...
- **Tokenized**: ▁సర్ ▁ఫ్రె డె రిక్ ▁వి లియ ం ▁హెర్ చె ల్ ▁( నవ ంబర్ ▁15 , ▁17 38 ▁- ▁ఆగష్టు ▁25 , ▁18 22 ) ▁( ఆ ంగ్ లం ః ▁W ...

**Example 2:**
- **Original**: వానరరాక్షససభామధ్యంబునఁ బరుషంబు లాడిన నద్దేవి పాతివ్రత్యవిషయసం
- **Tokenized**: ▁వానర రాక్షస సభ ా మధ్య ంబునఁ ▁బ రు ష ంబు ▁ల ాడిన ▁న ద్ దేవి ▁పాత ి వ్రత ్య విషయ సం

**Example 3:**
- **Original**: ఏసీసీ ప్రీమియర్ కప్ టోర్నీకి ముందు క్రికెట్ అసోసియేషన్ ఆఫ్ నేపాల్ సంచలన నిర్ణయం తీసుకుంది తమ జట్టు వన్డే కెప్టెన్గా రోహిత్ పౌడెల్ స్థానంలో స్టార్ స్పి...
- **Tokenized**: ▁ఏ సీసీ ▁ప్రీమియర్ ▁కప్ ▁టోర్నీ కి ▁ముందు ▁క్రికెట్ ▁అసోసియేషన్ ▁ఆఫ్ ▁నేపాల్ ▁సంచలన ▁నిర్ణయం ▁తీసుకుంది ▁తమ ▁జట్టు ▁వన్డే ▁కెప్టెన్ గా ▁రోహిత్ ▁పౌ డె ల్ ▁స్థానంలో ▁స్టార్ ▁స్పిన్నర్ ▁ఢిల్లీ ▁క్యాపిటల్ స్ ▁మాజీ ...

## Dataset Splits

To prepare for Phase 2 Language Model pretraining, the `final_corpus.jsonl` dataset was randomly shuffled and split into three sets:

- **Train Split (99%)**: 1,670,110 documents
- **Validation Split (0.5%)**: 8,334 documents
- **Test Split (0.5%)**: 8,537 documents

All splits are saved as JSONL files within `1_dataset_collection/telugu_spider/`.
