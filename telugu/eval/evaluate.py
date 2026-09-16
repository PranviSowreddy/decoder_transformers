import os
import json
import time
import argparse
import torch
import numpy as np
import sentencepiece as spm
from collections import Counter
from nltk.util import ngrams
import math

import sys; import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from configs.config import ModelConfig
from model.model import TransformerLM

try:
    import sacrebleu
    from rouge_score import rouge_scorer
except ImportError:
    print("Warning: sacrebleu and rouge_score are not installed. Please install them to compute BLEU/chrF/ROUGE.")
    sacrebleu = None
    rouge_scorer = None

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def load_data(data_dir, split):
    path = os.path.join(data_dir, f"{split}.bin")
    data = np.memmap(path, dtype=np.uint16, mode='r')
    return data

@torch.no_grad()
def evaluate_intrinsic(model, data, batch_size, block_size, device, sp_model):
    model.eval()
    losses = []
    
    # Process sequentially for exact evaluation (using non-overlapping chunks)
    n_chunks = len(data) // block_size
    # limit to max 500 chunks for speed if dataset is huge, but test set should be small enough
    n_chunks = min(n_chunks, 1000)
    
    for i in range(0, n_chunks * block_size, batch_size * block_size):
        end = min(i + batch_size * block_size, n_chunks * block_size)
        batch_tokens = data[i:end]
        
        # Reshape into (B, T)
        actual_batch_size = len(batch_tokens) // block_size
        if actual_batch_size == 0:
            break
            
        x = torch.from_numpy(batch_tokens[:actual_batch_size * block_size].astype(np.int64)).view(actual_batch_size, block_size)
        y = torch.from_numpy(data[i+1:i+1+actual_batch_size*block_size].astype(np.int64)).view(actual_batch_size, block_size)
        
        x, y = x.to(device), y.to(device)
        
        _, loss = model(x, y)
        losses.append(loss.item())
        
    avg_loss = np.mean(losses)
    ppl = math.exp(avg_loss)
    
    # Calculate BPB (Bits Per Byte)
    # We decode a chunk of tokens to string, count bytes, and calculate ratio
    sample_tokens = data[:100000].tolist()
    text = sp_model.decode(sample_tokens)
    num_bytes = len(text.encode('utf-8'))
    tokens_per_byte = len(sample_tokens) / num_bytes
    
    # CrossEntropy is in nats per token.
    # BPB = (Loss_in_nats / ln(2)) * tokens_per_byte
    bpb = (avg_loss / math.log(2)) * tokens_per_byte
    
    return avg_loss, ppl, bpb

def compute_diversity_metrics(generated_texts):
    unigrams = []
    bigrams = []
    total_tokens = 0
    
    for text in generated_texts:
        tokens = text.split()
        total_tokens += len(tokens)
        unigrams.extend(tokens)
        bigrams.extend(list(ngrams(tokens, 2)))
        
    distinct_1 = len(set(unigrams)) / total_tokens if total_tokens > 0 else 0
    distinct_2 = len(set(bigrams)) / len(bigrams) if len(bigrams) > 0 else 0
    
    # Repetition rate: 1.0 - distinct_2 is a simple proxy for repeated n-grams
    rep_rate = 1.0 - distinct_2
    
    return distinct_1, distinct_2, rep_rate

def generate_samples(model, sp_model, device, prompts, max_new_tokens=50, temperatures=[0.5, 1.0, 1.5]):
    model.eval()
    samples = {temp: [] for temp in temperatures}
    
    for prompt in prompts:
        # Encode prompt
        input_ids = sp_model.encode(prompt, out_type=int)
        x = torch.tensor([input_ids], dtype=torch.long).to(device)
        
        print(f"\n--- Prompt: {prompt} ---")
        for temp in temperatures:
            y = model.generate(x, max_new_tokens, temperature=temp)
            generated_tokens = y[0].tolist()
            text = sp_model.decode(generated_tokens)
            samples[temp].append(text)
            print(f"[Temp {temp}]: {text}")
            
    return samples

def compute_generation_metrics(model, data, sp_model, device, num_samples=100, prefix_len=32, gen_len=32, temperature=0.0):
    """
    Generate continuations for `num_samples` held-out prefixes at the given decoding
    temperature (0.0 = greedy) and score them against the true continuations with
    BLEU-4, chrF, and ROUGE-L. Returns (bleu, chrf, rouge_l, elapsed_seconds) so callers
    can compare both quality and cost across temperatures.
    """
    if sacrebleu is None or rouge_scorer is None:
        print("sacrebleu or rouge_score not available, skipping generation metrics.")
        return 0.0, 0.0, 0.0, 0.0

    model.eval()
    refs = []
    gens = []

    # Take contiguous chunks from test data
    chunk_size = prefix_len + gen_len
    total_needed = num_samples * chunk_size
    if len(data) < total_needed:
        num_samples = len(data) // chunk_size
        total_needed = num_samples * chunk_size

    tokens = data[:total_needed].tolist()

    decoding = "greedy" if temperature == 0.0 else f"temperature={temperature}"
    print(f"\nComputing BLEU/chrF/ROUGE-L on {num_samples} samples ({decoding})...")
    t0 = time.time()
    for i in range(num_samples):
        chunk = tokens[i*chunk_size : (i+1)*chunk_size]
        prefix_tokens = chunk[:prefix_len]
        ref_tokens = chunk[prefix_len:]

        ref_text = sp_model.decode(ref_tokens)
        refs.append(ref_text)

        x = torch.tensor([prefix_tokens], dtype=torch.long).to(device)
        y = model.generate(x, gen_len, temperature=temperature)

        # Only compare the generated continuation
        gen_tokens = y[0][prefix_len:].tolist()
        gen_text = sp_model.decode(gen_tokens)
        gens.append(gen_text)
    generation_time = time.time() - t0

    # BLEU and chrF using sacrebleu
    bleu = sacrebleu.corpus_bleu(gens, [refs])
    chrf = sacrebleu.corpus_chrf(gens, [refs])

    # ROUGE-L using rouge_score
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=False)
    rouge_l_scores = [scorer.score(r, g)['rougeL'].fmeasure for r, g in zip(refs, gens)]
    avg_rouge_l = np.mean(rouge_l_scores) * 100 # scale to 0-100 like BLEU/chrF
    elapsed = time.time() - t0

    print(f"  BLEU-4: {bleu.score:.2f} | chrF: {chrf.score:.2f} | ROUGE-L: {avg_rouge_l:.2f} "
          f"(generation: {generation_time:.1f}s, scoring: {elapsed - generation_time:.1f}s, total: {elapsed:.1f}s)")

    return bleu.score, chrf.score, avg_rouge_l, elapsed

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to ckpt_best.pt")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to sp_10000.model")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing test.bin")
    parser.add_argument("--prompts", type=str, nargs="+", default=["भारत", "The quick", "नेपाल", "తెలుగు"], help="List of prompt strings")
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    # Load tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)

    # Load checkpoint
    print(f"Loading checkpoint {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = ModelConfig(**checkpoint['config'])
    
    model = TransformerLM(config)
    
    state_dict = checkpoint['model']
    unwanted_prefix = '_orig_mod.'
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
            
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Load data
    print("Loading test data...")
    test_data = load_data(args.data_dir, 'test')
    
    # 1. Intrinsic Metrics
    print("\n--- Intrinsic Metrics ---")
    loss, ppl, bpb = evaluate_intrinsic(model, test_data, batch_size=8, block_size=config.max_seq_len, device=device, sp_model=sp)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Perplexity (PPL): {ppl:.4f}")
    print(f"Test Bits-Per-Byte (BPB): {bpb:.4f}")

    # 2. Generation & Diversity
    print("\n--- Generation Samples ---")
    samples = generate_samples(model, sp, device, args.prompts)
    
    print("\n--- Diversity Metrics ---")
    for temp, texts in samples.items():
        dist_1, dist_2, rep = compute_diversity_metrics(texts)
        print(f"Temp {temp}: Distinct-1: {dist_1:.4f} | Distinct-2: {dist_2:.4f} | Repetition Rate: {rep:.4f}")

    # 3. Reference-based Metrics: greedy decoding AND temperatures 0.5, 1.0, 1.5,
    # as required (a single greedy-only number does not show how quality trades off
    # against the more diverse/creative sampling settings used in generate_samples above).
    print(f"\n--- Reference-Based Metrics (greedy + temperatures 0.5, 1.0, 1.5) ---")
    decoding_settings = [("greedy", 0.0), ("temp=0.5", 0.5), ("temp=1.0", 1.0), ("temp=1.5", 1.5)]
    results = {}
    total_t0 = time.time()
    for label, temp in decoding_settings:
        bleu, chrf, rouge_l, elapsed = compute_generation_metrics(model, test_data, sp, device, temperature=temp)
        results[label] = {"bleu": bleu, "chrf": chrf, "rouge_l": rouge_l, "time_sec": elapsed}
    total_elapsed = time.time() - total_t0

    print(f"\n{'Decoding':<10} {'BLEU-4':>8} {'chrF':>8} {'ROUGE-L':>8} {'Time (s)':>10}")
    for label, m in results.items():
        print(f"{label:<10} {m['bleu']:>8.2f} {m['chrf']:>8.2f} {m['rouge_l']:>8.2f} {m['time_sec']:>10.1f}")
    print(f"\nTotal time for reference-based metrics across all 4 decoding settings: {total_elapsed:.1f}s")

if __name__ == '__main__':
    main()
