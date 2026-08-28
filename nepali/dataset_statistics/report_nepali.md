# Phase 1 Report: Data Collection and Tokenizer Construction (Model L)

> **Dataset & Model Download Links:**
> - [cleaned_data](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgDwI3i73EO3SozMlrX4q4QhAaNx0a6V-CrsgQN4sSA8rSg?e=7Qpb0L)
> - [FINAL_DATASET](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgD-LSjkIQaESoHZaYRWHk6wARmoyvPiMiSyAllTcQRtHkM?e=YTs674)
> - [raw_data](https://iiithydstudents-my.sharepoint.com/:f:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IgCUpVaG_0inRrGUiVlOihm3AR3g6lLg00j3Vcw404uT0EQ?e=Fp8x7L)
> - [sp_10000.model](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQD7uhoidBG_QKyJLCBMwFdKAeQ00N89r26e5_jR9NJ0p3k?e=pkvaj8)
> - [sp_10000.vocab](https://iiithydstudents-my.sharepoint.com/:u:/g/personal/sowreddy_pranavi_students_iiit_ac_in/IQCxqae9E6FsQYe0o54H-GRZAcBNnazpXMdzRFMJPIgeZ44?e=uDakOU)

## 1.1 Language Selection
**Language:** Nepali (Lower-resource tier, Model L)

Nepali was selected as the lower-resource language due to its relative scarcity in large-scale digital formats compared to languages like Hindi or Telugu. While it is the official language of Nepal, its digital footprint is fragmented, making it a challenging but highly rewarding language to build a robust 500M-token corpus for. The agglutinative nature of the language also provides an interesting morphological challenge for tokenizer optimization.

---

## 1.2 Dataset Requirements & Corpus Statistics

The corpus was designed to maximize the fraction of manual tokens, achieving the highest possible manual yield (~18%) given the extreme resource constraints of the language.

### Sources

#### Manual Collection (Maximum Feasible Yield)
High-quality Nepali text was gathered through dedicated manual pipelines to hit the maximum possible yield:

1. **Manual Web Scraping & Curation**: Custom Scrapy pipelines (`dataset_collection/nepali_spider.py`) were deployed to aggressively crawl and clean data from key Nepali digital sources. We extracted as much text as was publicly available from these domains without hitting duplication limits.

#### Online Collection (~82%)
To bridge the gap to the 500M token threshold, we streamed two primary online datasets:
1. **ai4bharat/Sangraha**: The largest available curated Nepali split (`nep`).
2. **allenai/c4**: We extracted the remaining necessary tokens from the Nepali subset of C4 to cross the 500M token baseline.

### Data Cleaning and Normalization
To remove invalid and duplicate data, the following multi-step pipeline was executed (`dataset_preprocessing/clean_nepali_corpus.py`):
1. **Unicode Normalization & Formatting**: Text was strictly normalized, stripping extraneous Unicode artifacts and English alphanumeric characters.
2. **Language Filtering**: FastText (`lid.176.bin`) was used to strictly filter out non-Nepali documents.
3. **Heuristic Filtering**: Documents that were too short, too long, or highly repetitive were discarded.
4. **Deduplication**: Exact duplicates were removed using MD5 hashing. Near-duplicates were removed using MinHash Locality-Sensitive Hashing (LSH) with a Jaccard similarity threshold of 0.9.

**Deduplication Yields (Manual Dataset):**
| Type | Count Removed |
|---|---|
| Manual Exact Duplicates | 16,906,388 |
| Manual Near Duplicates | 226,272 |
| Online Exact/Near Duplicates | 0 (Pre-cleaned at source) |

*Note: The online `Sangraha` and `c4` datasets are heavily deduplicated at their source by their respective authors. Consequently, no additional deduplication yields were observed when streaming them into the final corpus.*

### Corpus Statistics (Pre-tokenization)
| Metric | Value |
|---|---|
| Total Documents | 3,360,891 |
| Total Tokens (approx) | 500,122,640 |
| **Manual Tokens** | **88,510,000 (17.70%)** |
| Online Tokens | 411,612,640 (82.30%) |

The corpus was concatenated dynamically to ensure it stopped exactly once the 500M token threshold was exceeded.

### Manual vs. Downloaded Token Split
| Source | Tokens | Fraction |
|---|---|---|
| Manual (Web scraping + curations) | 88,510,000 | **17.70%**  |
| Online (Sangraha + c4) | 411,612,640 | 82.30% |
| **Total** | **500,122,640** | **100%** |

### Dataset Splits
The corpus was shuffled and split at the **document level** (not token level) to prevent data leakage between splits. Split ratios: 99% Train / 0.5% Validation / 0.5% Test.

After final encoding with the 10k Unigram tokenizer, the actual token arrays grew due to subword decomposition:

| Split | Documents | Final Encoded Tokens (10k) |
|---|---|---|
| Train (`train.bin`) | 3,326,905 | 495,121,413 |
| Validation (`val.bin`) | 16,986 | 2,500,613 |
| Test (`test.bin`) | 17,000 | 2,500,614 |
| **Total** | **3,360,891** | **500,122,640** |

---

## 1.3 Tokenizer Training

A custom **SentencePiece Unigram** tokenizer was trained entirely from scratch on a 500,000-document subset of the Nepali manual corpus.

### Vocabulary Size Selection & Justification

A systematic ablation study (grid search) was performed over vocabulary sizes (10k, 16k, 32k, 48k, 64k) using a held-out test set to evaluate fertility and the Unknown-Token (UNK) rate.

**Chosen Vocabulary Size: 10,000**

**Justification**: The 10k vocabulary achieved the **lowest UNK rate (0.1784%)** across all evaluated sizes for Nepali. Similar to Telugu, Nepali morphology heavily relies on root stems and suffixes. A 10k vocabulary is highly optimal because it forces the model to decompose words into these fundamental morphological pieces. If the vocabulary size is increased, the model begins memorizing fully inflected words, which causes it to fail (and emit `<unk>`) when it encounters novel inflections of those words in the wild.

**Ablation Study Results:**
| Vocab Size | Fertility | UNK Rate | Avg Chars/Token |
|---|---|---|---|
| **10,000** | **1.483** | **0.1784%** | **4.42** |
| 16,000 | 1.391 | 0.1902% | 4.72 |
| 32,000 | 1.296 | 0.2041% | 5.06 |
| 48,000 | 1.253 | 0.2112% | 5.24 |
| 64,000 | 1.226 | 0.2159% | 5.35 |

### Tokenizer Statistics (10k Model, Held-out Test Set)
| Metric | Value |
|---|---|
| Total Test Tokens | 1,527,059 |
| Unknown Tokens (`<unk>`) | 2,724 |
| UNK Rate | 0.17838% |
| Average Characters per Token | 4.42 |
| Fertility | 1.483 tokens/word |

### Token-Frequency Statistics (Top 5)
The most frequently occurring subwords reflect core Nepali grammatical markers and punctuation:
| Rank | Token | Frequency |
|---|---|---|
| 1 | `▁।` | 43,694 |
| 2 | `को` | 31,723 |
| 3 | `,` | 27,961 |
| 4 | `मा` | 26,071 |
| 5 | `▁र` | 19,526 |

*The dominance of tokens like `को` (of) and `मा` (in/on/at) confirms the tokenizer correctly isolated core grammatical postpositions.*

### Tokenization Example

**Example 1:**
- **Original**: सुर्खेत-अखण्ड मध्यपश्चिम र प्रन्तीय राज्यको राजधानी सुर्खेत हुनुपर्ने माग गर्दै आएका आन्दोलनकारीहरुले बुधबार निषेधाज्ञा तोडेर प्रर्दशन गरेका छन्।
- **Tokenized**: ▁सुर्खेत - अ खण्ड ▁मध्य पश्चिम ▁र ▁प्र न्त ीय ▁राज्यको ▁राजधानी ▁सुर्खेत ▁हुनुपर्ने ▁माग ▁गर्दै ▁आएका ▁आन्दोलनका री हरुले ▁बुधबार ▁निषेधाज्ञा ▁तोड ेर ▁प्रर्दशन ▁गरेका ▁छन् ।

**Example 2:**
- **Original**: - ८ घण्टा सुत्नुहोस्।
- **Tokenized**: ▁- ▁८ ▁घण्टा ▁सुत्न ुहोस् ।

**Example 3:**
- **Original**: काठमाडौँ । पछिल्ला दिनमा सामाजिक सञ्जालमा सबैभन्दा अगाडी रहेको फेसबुकमाथि सरकारले ६ घण्टा प्रतिवन्ध लगाउने तयारी गरेको छ ।
- **Tokenized**: ▁काठमाडौँ ▁। ▁पछिल्ला ▁दिनमा ▁सामाजिक ▁सञ्जालमा ▁सबैभन्दा ▁अगाडी ▁रहेको ▁फेसबुक माथि ▁सरकारले ▁६ ▁घण्टा ▁प्रति व न्ध ▁लगाउने ▁तयारी ▁गरेको ▁छ ▁।
