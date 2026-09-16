# Phase 2 Report: Model Implementation, Pretraining, and Evaluation (Nepali / Model L)

**Checkpoints:**
The finalized checkpoints are located at:
- `nepali/checkpoints/ckpt_best.pt`

## 1. Required Architecture (Decoder-only Transformer)

### 1.1 Input Representation

The input representation stage maps raw token IDs to dense vector representations that the model can process, injecting both semantic and positional information.

#### Token Embeddings
We map token IDs to dense vectors using an embedding matrix. 
- **Vocabulary Size:** 10,000 (from Phase 1 SentencePiece tokenizer).
- **Model Dimension ($d$):** 512
- **Embedding Matrix Shape:** (10,000 × 512)

This means every discrete token from the 10k vocabulary is mapped to a 512-dimensional continuous vector.

#### Positional Embeddings
Since self-attention operations are inherently permutation invariant (they have no concept of word order), position must be explicitly injected. 

**Choice:** We implemented **Learned Absolute Positional Embeddings** (as opposed to sinusoidal or relative schemes like RoPE).
- **Why:** Learned absolute positional embeddings are conceptually simple, highly effective for fixed-context tasks, and are the standard choice for GPT-style models (like GPT-2 and GPT-3). Given our ~25M parameter constraint, they add very little overhead ($1024 \times 512 \approx 0.52\text{M}$ parameters) while allowing the model to adaptively learn exactly how different absolute positions should interact.
- **Sequence Length Constraint:** This approach strictly constrains the maximum sequence length the model can handle to our predefined `max_seq_len` (which we set to **1024**). Because the model only instantiates an embedding matrix of size $(1024 \times 512)$, it physically cannot process a token at position index $1024$ or beyond. Attempting to feed a sequence longer than 1024 tokens would result in an `IndexError` during the forward pass since there is no learned vector to look up for that position.

#### Combining Embeddings and Dropout
The token embedding and the positional embedding are added together:
$$ X_{\text{input}} = \text{TokenEmbed}(X) + \text{PosEmbed}(\text{positions}) $$
Following this addition, we apply an embedding dropout layer (with $p=0.1$) to regularize the network and prevent overfitting on specific token-position combinations.

### 1.2 Multi-head Causal Self-Attention

Self-attention allows the model to weigh the importance of different prior tokens in the sequence when computing the representation of the current token.

#### Projections
The input $X$ is linearly projected into three matrices: Queries ($Q$), Keys ($K$), and Values ($V$), all of dimension $d=512$. Since we use 8 heads, these are split and reshaped into `(B, h, T, d_k)`, where $h=8$ and $d_k = 512 / 8 = 64$. 

#### Scaled Dot-Product & Causal Masking
We compute the attention scores by taking the dot product of $Q$ and $K^T$, scaled down by $\frac{1}{\sqrt{d_k}}$ (to prevent the softmax from vanishing gradients). 
Crucially, since this is a causal (auto-regressive) language model, we must prevent information from the future from leaking into the past. We enforce this using a **Causal Mask** (an upper-triangular matrix of `-inf`). Before applying softmax, we add this mask to the scores:
$$ \text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + \text{Mask}\right)V $$

#### Output Projection
After multiplying the attention probabilities by $V$, we concatenate the heads by transposing back to `(B, T, h, d_k)` and calling `.contiguous().view(B, T, d)`. Finally, we apply a linear output projection $W_O$ (and a residual dropout) to mix the information across heads back into the model dimension.

### 1.3 Transformer Block

We stack $N=6$ identical Transformer blocks. Each block contains:

1. **Multi-head causal self-attention sublayer**: (As described above).
2. **Position-wise feed-forward network (FFN)**: Consists of two linear layers. The first expands the dimension from $d=512$ to $d_{ff}=2048$, followed by a GELU non-linearity. The second projects back to $d=512$. 
3. **Residual connections & Layer Normalization**: We employ a **pre-norm** architecture. 
   - *Why pre-norm?* In a pre-norm configuration, layer normalization is applied *before* the attention and FFN sublayers, and the residual connections bypass them completely. This creates an uninterrupted gradient path from the output straight to the input, making training significantly more stable for deep networks compared to post-norm (where gradients must flow *through* the normalization layers).
4. **Dropout**: Applied to the attention probabilities, the output of the attention projection, and the output of the FFN, all with $p=0.1$.

The entire stack is followed by a **final layer normalization** to stabilize the representations before the output head.

### 1.4 Output Head and Objective

#### Output Head
A final linear projection maps the $512$-dimensional output of the Transformer stack to our vocabulary size of $10,000$, producing the next-token logits.

**Weight Tying:** We tied the weights of this final linear projection to the input token embedding matrix (`self.lm_head.weight = self.token_embedding.weight`). 
- *Parameter Saving & Justification:* Tying the weights saves $10,000 \times 512 \approx 5.12\text{M}$ parameters, which is roughly 20% of our total budget. Conceptually, this makes sense: the representation of a token used as an input (embedding) should reside in the same semantic vector space as the representation used to predict it (output logit).

#### Objective
We train the model using the standard **Causal Language Modeling (CLM) objective**. The model processes a sequence of tokens $X_{1:T}$ and is trained to predict $X_{2:T+1}$. We compute the cross-entropy loss between the predicted logits at position $t$ and the actual target token at position $t+1$, averaged over all $T$ positions in the batch.

---

## 2. Configuration and Reporting

To hit the target budget of roughly 25M trainable parameters, we chose the following depth/width trade-off:
- `vocab_size`: 10,000
- `d_model`: 512
- `n_layers`: 6
- `n_heads`: 8 ($d_k = 64$)
- `d_ff`: 2048
- `max_seq_len`: 1024

**Parameter Count Breakdown:**
- Embeddings: $10,000 \times 512$ (token) $+ 1024 \times 512$ (position) $\approx 5.64\text{M}$
- Each Transformer Layer: $\approx 3.15\text{M}$ (Attention $\approx 1.05\text{M}$, FFN $\approx 2.10\text{M}$) $\times 6$ layers $\approx 18.9\text{M}$
- Output Head: $0$ (weights tied)
- **Total:** $\approx 24.55\text{M}$ parameters per model.

This configuration prioritizes sufficient embedding dimensionality ($512$) and standard expansion ratios ($d_{ff} = 4d$), scaling the depth to exactly fit the remaining parameter budget ($N=6$). All hyperparameters are recorded in `nepali/configs/config.json`.

---

## 3. Pretraining

Model L was pretrained on the monolingual Nepali corpus (approx. 500M tokens).

Training was orchestrated using a custom PyTorch training loop (`nepali/train/train.py`) utilizing memory-mapped arrays (`np.memmap`) to load the contiguous `.bin` token sequences efficiently.

- **Optimizer:** `AdamW` ($\beta_1=0.9, \beta_2=0.95$, weight decay $0.1$).
- **Learning Rate Schedule:** Cosine annealing with a linear warmup. The learning rate linearly warmed up to $6\times 10^{-4}$ over the first 2,000 steps, then decayed via a cosine curve to a minimum of $6\times 10^{-5}$ over 100,000 steps.
- **Validation & Checkpointing:** The script evaluates validation cross-entropy periodically. Checkpoints (containing model weights, optimizer states, step number, and config) are saved periodically, alongside a distinct `ckpt_best.pt` representing the lowest validation loss achieved.

### 3.1 Training Logs and Loss Curves (Deliverable 4)

Model L (Nepali) showed excellent convergence. The Kaggle session ran until its absolute 12-hour timeout limit (reaching step 40,600), which exceeds our 500M token pretraining requirement by over 10,000 steps. The loss safely plateaued and reached a low absolute value (~3.55), which reflects the difference in vocabulary fertility between languages rather than pure model superiority.

![Model L Pretraining Loss Curve](loss_curve_l.png)

Because the model exceeded 30k iterations (~500M tokens) and its loss curves had fully plateaued, we utilized the `ckpt_best.pt` checkpoint for all downstream evaluations.

---

## 4. Language Modeling and Attention Evaluation

### 4.1 Generation Quality & Qualitative Notes

During qualitative evaluation, we observed that **Model L exhibited catastrophic data contamination and memorization**. 

When prompted to generate open-ended Nepali text, Model L occasionally generated raw Python code verbatim, such as:

```python
remove_papermill_header.py(620 B)
# pylint: disable=missing-module-docstring
import re
from nbconvert.preprocessors import Preprocessor

class RemovePapermillHeader(Preprocessor):
  # pylint: disable=missing-class-docstring
...
```

**Discussion on Data Contamination:**
Because high-quality Nepali data is scarce, we had to rely on aggressive web scraping and large, loosely-filtered datasets like C4 to reach the 500M token threshold. As a result, noisy English text and code snippets leaked into the corpus. Due to the limited vocabulary size (10k) and model capacity (~25M), the model memorized these anomalous high-frequency English coding snippets rather than learning robust Nepali semantics.

### 4.2 Language Modeling Metrics (Deliverables 5 & 6)

We evaluated the model on its held-out test set. 

| Metric | Model L (Nepali) |
| :--- | :--- |
| **Test Loss** | 3.76 |
| **Perplexity (PPL)** | 42.92 |
| **Bits-Per-Byte (BPB)** | 0.567 |
| **Distinct-1 (Temp 1.0)** | 0.851 |
| **Distinct-2 (Temp 1.0)** | 0.958 |
| **Repetition Rate (Temp 1.0)** | 0.042 |

**Reference-based metrics across decoding settings (`eval/evaluate.py`, 100 held-out
32-token prefix/continuation pairs per setting):**

| Decoding | BLEU-4 | chrF | ROUGE-L | Generation time (100 samples) |
| :--- | :---: | :---: | :---: | :---: |
| Greedy | 5.72 | 16.22 | 6.86 | 33.1s |
| Temperature 0.5 | 6.12 | 16.11 | 6.44 | 57.7s |
| Temperature 1.0 | 5.07 | 15.65 | 3.86 | 51.1s |
| Temperature 1.5 | 0.66 | 13.96 | 1.40 | 58.4s |

(Total: 200.3s / ~3.3 min for all four settings, measured on an Apple Silicon MPS device.)

**Why Reference-Based Metrics are Uninformative for Open-Ended Generation:**
The BLEU, chrF, and ROUGE-L scores are low across every decoding setting. This is entirely expected and highlights why these metrics are not informative for open-ended causal language modeling. These metrics rely on exact n-gram matching against a single reference continuation. In open-ended generation, there are practically infinite valid ways to continue a sentence. A model might generate a grammatically perfect and highly coherent sentence that simply diverges semantically from the specific reference text. Unlike Model H, all three metrics for Model L *decrease monotonically* as temperature rises (BLEU-4 5.72 → 0.66, chrF 16.22 → 13.96, ROUGE-L 6.86 → 1.40) rather than chrF holding up or improving — consistent with the Phase 2 finding that Model L's noisier training corpus produced a less confident, more easily-derailed model: greedy/low-temperature decoding still leans on memorized high-frequency continuations (scoring reasonably on all three metrics), but added randomness pushes it off those memorized patterns faster than it does for Model H.

### 4.3 Attention Visualization & Analysis (Deliverable 7)

We generated attention heatmaps and computed the entropy and mean distance for all heads across all layers.

*Note: Heatmap images (`attention_layer_0.png`, `attention_layer_5.png`) are provided in the `attention_plots_l` directory.*

**Summary of Attention Behavior:**
- **Layer 0 (Early Layers):** Attention is highly localized and diffuse. Mean distances are short (~1.0 to 1.3), and entropy is high (typically >0.8). The model is primarily looking at adjacent tokens to build basic n-gram syntactic relationships.
- **Middle Layers:** We observe specialization. Some heads continue to focus locally, while others develop lower entropy (~0.1 to 0.4) and longer mean distances (>1.8), indicating they have learned to track specific grammatical dependencies (e.g., subject-verb agreement) across the sequence.
- **Layer 5 (Deep Layers):** The attention becomes highly distinct. Several heads "collapse" to zero entropy, focusing almost entirely on a single highly-informative context token, while others remain diffuse to aggregate broader semantic context before the final output projection.

**Local vs. Content-Based Heads and Model Differences:**
By observing the heatmaps and entropy profiles, heads with extremely low mean distances and high entropies act as **local/positional heads**, strictly attending to the previous 1-2 tokens to maintain grammatical flow. Conversely, heads with high mean distances and zero entropy in deeper layers act as **content-based heads**, skipping local context to retrieve specific entities from earlier in the sequence. Model L (Nepali) retains higher entropy across more heads compared to a cleaner model. This difference likely stems from the noisy, scraped Nepali data forcing a more diffuse attention distribution compared to a model learning deterministic grammatical rules.
