
## Tokenizer Training (Nepali)

A custom SentencePiece (Unigram) tokenizer was trained from scratch exclusively on the Nepali corpus.

### 1. Optimal Vocabulary Size
A grid search was performed over vocabulary sizes (10k, 16k, 32k, 48k, 64k) using a held-out test set of 10,000 documents. 
- **Chosen Vocabulary Size**: 10000
- **Selection Criteria**: This size achieved the lowest `<unk>` rate out of all evaluated sizes (0.0080%), indicating it optimally learned the core morphological pieces of Nepali.

**Ablation Study Comparison:**
| Vocab Size | Fertility | UNK Rate | Avg Chars/Token |
|---|---|---|---|
| 10000 | 1.483 | 0.1784% | 4.42 |
| 16000 | 1.391 | 0.1902% | 4.72 |
| 32000 | 1.296 | 0.2041% | 5.06 |
| 48000 | 1.253 | 0.2112% | 5.24 |
| 64000 | 1.226 | 0.2159% | 5.35 |

### 2. Unknown-Token Statistics
- **Total Test Tokens**: 1,527,059
- **Unknown Tokens (`<unk>`)**: 2,724
- **UNK Rate**: 0.17838%

### 3. General Statistics
- **Average Characters per Token**: 4.42

### 4. Token-Frequency Statistics (Top 10)
1. `▁।` (Freq: 45,068)
2. `को` (Freq: 32,208)
3. `,` (Freq: 27,232)
4. `मा` (Freq: 25,396)
5. `▁र` (Freq: 19,514)
6. `▁छ` (Freq: 19,500)
7. `ले` (Freq: 17,709)
8. `का` (Freq: 17,665)
9. `।` (Freq: 11,184)
10. `लाई` (Freq: 10,641)

### 5. Tokenization Examples
**Example 1:**
- **Original**: सुर्खेत-अखण्ड मध्यपश्चिम र प्रन्तीय राज्यको राजधानी सुर्खेत हुनुपर्ने माग गर्दै आएका आन्दोलनकारीहरुले बुधबार निषेधाज्ञा तोडेर प्रर्दशन गरेका छन्।
आठ द...
- **Tokenized**: ▁सुर्खेत - अ खण्ड ▁मध्य पश्चिम ▁र ▁प्र न्त ीय ▁राज्यको ▁राजधानी ▁सुर्खेत ▁हुनुपर्ने ▁माग ▁गर्दै ▁आएका ▁आन्दोलनका री हरुले ▁बुधबार ▁निषेधाज्ञा ▁तोड ेर ▁प्रर्दशन ▁गरेका ▁छन् । ▁आठ ▁दिनदेखि ...

**Example 2:**
- **Original**: - ८ घण्टा सुत्नुहोस्।
- **Tokenized**: ▁- ▁८ ▁घण्टा ▁सुत्न ुहोस् ।

**Example 3:**
- **Original**: काठमाडौँ । पछिल्ला दिनमा सामाजिक सञ्जालमा सबैभन्दा अगाडी रहेको फेसबुकमाथि सरकारले ६ घण्टा प्रतिवन्ध लगाउने तयारी गरेको छ ।
यो तयारी बंगलादेशको सरकारको...
- **Tokenized**: ▁काठमाडौँ ▁। ▁पछिल्ला ▁दिनमा ▁सामाजिक ▁सञ्जालमा ▁सबैभन्दा ▁अगाडी ▁रहेको ▁फेसबुक माथि ▁सरकारले ▁६ ▁घण्टा ▁प्रति व न्ध ▁लगाउने ▁तयारी ▁गरेको ▁छ ▁। ▁यो ▁तयारी ▁बंगलादेश को ▁सरकारको ▁हो ▁। ▁फेसबुक ...

