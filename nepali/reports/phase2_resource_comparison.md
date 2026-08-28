# Phase 2: Resource-Level Comparison 

The parallel development of Model H (Telugu, High-Resource) and Model L (Nepali, Low-Resource) provided critical insights into how data availability impacts all stages of LLM pretraining:

## 1. Tokenizer Fertility and Information Density
Because Telugu has a robust digital presence and cleaner corpora, our Phase 1 tokenizer learned a highly efficient vocabulary, allowing it to pack a vast amount of meaning into each token. Nepali, constrained by scraped and noisy data, suffered from lower fertility. This was empirically proven during evaluation: while Model L achieved a vastly "superior" Perplexity (42.91 vs 69.48), Model H actually compressed the language more effectively, achieving a better Bits-Per-Byte score (0.546 vs 0.566). BPB revealed that the Nepali model's low perplexity was an illusion caused by predicting easier, fragmented subwords rather than complex semantic concepts.

## 2. Corpus Quality and "The Curse of 500M Tokens"
To reach the required 500M token threshold for Model L, we were forced to aggressively scrape the web and utilize loosely filtered datasets (like C4). The consequences were severe. Model L memorized high-frequency noise—specifically raw English code snippets and HTML tags—that had leaked into the dataset. When generating text, Model L occasionally output raw Python code verbatim instead of Nepali. Model H, utilizing a highly curated news/Wikipedia corpus, never exhibited this behavior, producing significantly more coherent and domain-appropriate continuations.

## 3. Training Dynamics
Both models successfully converged using an identical ~25M parameter architecture and training configuration. However, the qualitative results prove that compute and parameter counts are entirely bottlenecked by data quality. Model H saturated its capacity learning the morphological rules of Telugu, while Model L wasted significant parameter budget memorizing English artifacts and noise. 

Ultimately, this project demonstrates that in low-resource settings, aggressive corpus expansion to hit arbitrary token counts is counterproductive; a smaller, highly-curated dataset would have likely produced a more robust Nepali model than a noisy 500M token corpus.
