# Phase 1 Report: Data Collection and Tokenizer Construction (Model H)

> **Dataset & Model Download Links:**
> - [CLEANED_DATA](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgB6yp4ulF9iQIzg2BTEV2fsAVChZBX6goLUc8OBC7eM3M4?e=frenbF)
> - [FINAL_DATA](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgA84d2eawRVSYvflZfkwmxcAffKg20iwr4TGLkt2vN8DDQ?e=05oLX7)
> - [raw_data](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgCuOIcyUCcXS7vvfXjfLOi_AaYsENggh5cYf_yVgrR-QHc?e=zgS7vy)
> - [sp_10000.model](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQDcXKyQh_4vQZ_gDzczZ3ZHAYMtgAnDzWVCfRX9ivC3xFw?e=FYcxZd)
> - [sp_10000.vocab](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQARVuM6FmEiRpGuXrV163fkAbvQvvoM074NzjpZJbRVGOk?e=AcuztY)

## 1.1 Language Selection
**Language:** Telugu (Higher-resource tier, Model H)

Telugu was selected as the higher-resource non-English Indian language due to its status as a classical language with a massive speaker base (~85M speakers) and a rapidly growing digital footprint. Abundant public text is available across digital encyclopedias (Wikipedia, Wikisource) and heavily active daily news publications (Eenadu, Sakshi, Samayam, etc.), making it highly suitable for training a robust large language model at the ~500M token scale.

---

## 1.2 Dataset Requirements & Corpus Statistics

The corpus was strictly designed to maintain a **20% manual / 80% online** token split, satisfying the requirement that at least 20% of final training tokens come from manual collection.

### Sources

#### Manual Collection (≥20% requirement)
High-quality Telugu text was gathered through two dedicated manual pipelines:

1. **PDF OCR Pipeline** (`scripts/collect/ocr_pdfs.py`): A custom OCR pipeline was developed using **EasyOCR** and **PyMuPDF**. This script rendered Telugu PDF documents — including offline literature, government documents, and textbooks — at **2x resolution** and extracted raw Telugu text. This ensures the corpus contains formal, book-quality language that is not available online.

2. **Manual Web Scraping & Curation**: Telugu text was manually scraped, cleaned, and compiled into structured `.txt` and `.jsonl` files from hand-curated sources.

Custom Scrapy pipelines were deployed to continuously crawl **10 primary Telugu websites** across news, literature, and encyclopedic domains:
- Wikipedia (`te.wikipedia.org`)
- Wikisource (`te.wikisource.org`)
- Eenadu (`www.eenadu.net`)
- Sakshi (`www.sakshi.com`)
- Samayam (`telugu.samayam.com`)
- Andhrajyothy (`www.andhrajyothy.com`)
- OneIndia (`telugu.oneindia.com`)
- NTNews (`www.ntnews.com`)
- Prajasakti (`www.prajasakti.com`)
- V6 Velugu (`www.v6velugu.com`)

These manual sources were fully consumed during corpus construction. The pipeline tracked token counts continuously to hit the exact 20% target.

#### Online Collection (80%)


The **ai4bharat/Sangraha** Telugu split (public Hugging Face corpus) was streamed to supplement the online token budget to ensure the 80% online target was met.

### Data Cleaning and Normalization
To remove invalid and duplicate data, the following multi-step pipeline was executed:
1. **Unicode Normalization & Formatting**: Text was strictly normalized, stripping extraneous Unicode artifacts, English alphanumeric characters, and excessive punctuation to ensure a purely monolingual Telugu training signal.
2. **Language Filtering**: FastText (`lid.176.bin`) was used to strictly filter out non-Telugu documents.
3. **Heuristic Filtering**: Documents that were too short (<5 words), too long (>100k characters), highly repetitive, or had an excessive symbol-to-word ratio were discarded.
4. **Deduplication**: Exact duplicates were removed using MD5 hashing. Near-duplicates were removed using MinHash Locality-Sensitive Hashing (LSH) with a Jaccard similarity threshold of 0.9.

**Deduplication Yields:**
| Type | Count Removed |
|---|---|
| Manual Exact Duplicates | 288 |
| Manual Near Duplicates | 5,541 |
| Online Exact Duplicates | 174,585 |
| Online Near Duplicates | 1,368 |

### Corpus Statistics (Pre-tokenization)
| Metric | Value |
|---|---|
| Total Documents | 1,889,214 |
| Total Tokens (proxy via initial SP model) | 500,000,493 |
| **Manual Tokens** | **100,000,027 (20.00%)** |
| Online Tokens | 400,000,466 (80.00%) |

The corpus was built using a SentencePiece proxy model that counted tokens on-the-fly to ensure the corpus stopped at exactly 500M tokens, perfectly hitting the project target.

### Manual vs. Downloaded Token Split
| Source | Tokens | Fraction |
|---|---|---|
| Manual (OCR + hand-curated) | 100,000,027 | **20.00%**  |
| Online (web scraping + Sangraha) | 400,000,466 | 80.00% |
| **Total** | **500,000,493** | **100%** |

### Dataset Splits
The corpus was shuffled and split at the **document level** (not token level) to prevent data leakage between splits. Split ratios: 99% Train / 0.5% Validation / 0.5% Test.

After final encoding with the 10k Unigram tokenizer, the actual token arrays grew slightly because Telugu's agglutinative words were decomposed into more subword pieces than the proxy model estimated:

| Split | Documents | Final Encoded Tokens (10k) |
|---|---|---|
| Train (`train.bin`) | 1,870,580 | 539,558,888 |
| Validation (`val.bin`) | 9,228 | 2,694,657 |
| Test (`test.bin`) | 9,406 | 2,813,827 |
| **Total** | **1,889,214** | **545,067,372** |



---

## 1.3 Tokenizer Training

A custom **SentencePiece Unigram** tokenizer was trained entirely from scratch on the Telugu corpus. No pretrained tokenizers were used.

### Vocabulary Size Selection & Justification

A systematic ablation study (grid search) was performed over vocabulary sizes using a held-out test set of **10,000 documents** to evaluate two key metrics:
- **Fertility**: Average number of subword tokens per whitespace word. Lower = better context window usage; too low may mean over-segmentation.
- **UNK Rate**: Fraction of test tokens mapped to `<unk>`. Lower = better generalization.

**Ablation Study Results:**
| Vocab Size | Fertility | UNK Rate | Avg Chars/Token |
|---|---|---|---|
| **10,000** | **1.777** | **0.1389%** | **4.48** |
| 16,000 | 1.620 | 0.1524% | 4.91 |
| 32,000 | 1.441 | 0.1713% | 5.52 |
| 48,000 | 1.362 | 0.1812% | 5.84 |
| 64,000 | 1.316 | 0.1876% | 6.05 |

**Chosen Vocabulary Size: 10,000**

**Justification**: The 10k vocabulary achieves the **lowest UNK rate (0.1389%)** across all evaluated sizes. This is significant because Telugu is a highly agglutinative language — words are formed by chaining stems with suffixes (e.g., *పోవాలనుకుంటున్నాను* = "I am thinking of going"). A 10k vocabulary is optimal because it forces the model to learn the fundamental morphological roots and suffix patterns, enabling it to decompose any unseen agglutinative word into its constituent parts. Larger vocabularies (32k, 64k) begin memorizing full inflected forms, which paradoxically increases the UNK rate on new text containing novel inflections. The fertility of 1.777 is well within a healthy range for downstream LLM training.

### Tokenizer Statistics (10k Model, Held-out Test Set)
| Metric | Value |
|---|---|
| Total Test Tokens | 2,872,003 |
| Unknown Tokens (`<unk>`) | 3,989 |
| UNK Rate | 0.13889% |
| Average Characters per Token | 4.48 |

### Token-Frequency Statistics (Top 10)
The most frequently occurring subwords in the held-out test set reflect Telugu's core grammatical suffixes:
| Rank | Token | Frequency |
|---|---|---|
| 1 | `ను` | 27,867 |
| 2 | `ం` | 27,612 |
| 3 | `లో` | 25,759 |
| 4 | `లు` | 24,667 |
| 5 | `▁ఈ` | 21,276 |
| 6 | `▁` | 20,860 |
| 7 | `కు` | 20,691 |
| 8 | `ని` | 19,554 |
| 9 | `ల` | 17,446 |
| 10 | `గా` | 17,387 |

*The dominance of suffixes like `ను`, `లో`, `లు`, `కు` confirms the tokenizer has correctly learned Telugu's agglutinative morphology.*

### Tokenization Examples

**Example 1:**
- **Original**: ఐస్ క్రికెట్ మళ్లీ ఓడిన సెహ్వాగ్ టీం
- **Tokenized**: ▁ఐ స్ ▁క్రికెట్ ▁మళ్లీ ▁ఓడి న ▁సె హ్ వా గ్ ▁టీం

**Example 2:**
- **Original**: మార్చుఈ చెట్టు భారతదేశమంతట వ్యాపించి ఉంది సముద్రమట్టంనుండి అడుగుల ఎత్తు వ్యాపించి పెరుగుతుంది ఈచెట్టు పచ్చిక మైదానాలుబయలు ప్రదేశాలలోను పెరుగుతుంది విద...
- **Tokenized**: ▁మార్చు ఈ ▁చెట్టు ▁భారతదేశ మంత ట ▁వ్యాపించ ి ▁ఉంది ▁సముద్ర మ ట్ట ం నుండి ▁అడుగుల ▁ఎత్తు ▁వ్యాపించ ి ▁పెరుగుతుంది ▁ఈ చె ట్టు ▁పచ్చ ిక ▁మైదాన ాలు బ య లు ▁ప్రదేశాల ...

**Example 3:**
- **Original**: ప్రైవేట్ రంగ బ్యాంకింగ్ దిగ్గజం ఐసీఐసీఐ బ్యాంక్ ఆగస్టు నుంచి అమల్లోకి వచ్చే కొత్త పొదుపు ఖాతాలకు కనీస సగటు బ్యాలెన్స్ ఎంఏబీ నిబంధనల్లో మార్పులు తీసుకొ...
- **Tokenized**: ▁ప్రైవేట్ ▁రంగ ▁బ్యాంకింగ్ ▁దిగ్గజం ▁ఐ సీ ఐ సీ ఐ ▁బ్యాంక్ ▁ఆగస్టు ▁నుంచి ▁అమల్లోకి ▁వచ్చే ▁కొత్త ▁పొదుపు ▁ఖాతా లకు ▁కనీస ▁సగటు ▁బ్యాలెన్స్ ▁ఎం ఏ బీ ▁నిబంధనల ్లో ▁మార్పులు ▁తీసుకొచ్చింది ▁అందులో ▁భాగంగా ...
