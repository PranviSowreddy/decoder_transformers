import os
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sentencepiece as spm
from math import log

# Use a font with Devanagari glyph coverage so heatmap tick labels (Nepali
# tokens) render correctly instead of missing-glyph boxes.
plt.rcParams['font.family'] = 'Devanagari Sangam MN'

import sys; import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from configs.config import ModelConfig
from model.model import TransformerLM

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def plot_attention_heatmaps(attentions, tokens, layer_idx, head_idxs, out_dir):
    """
    attentions: list of tensors of shape (B, h, T, T)
    tokens: list of strings (length T)
    layer_idx: int
    head_idxs: list of ints
    """
    attn_matrix = attentions[layer_idx][0].detach().cpu().numpy() # (h, T, T)
    
    fig, axes = plt.subplots(1, len(head_idxs), figsize=(5 * len(head_idxs), 5))
    if len(head_idxs) == 1:
        axes = [axes]
        
    for ax, h in zip(axes, head_idxs):
        sns.heatmap(attn_matrix[h], xticklabels=tokens, yticklabels=tokens, cmap="viridis", ax=ax, square=True)
        ax.set_title(f"Layer {layer_idx}, Head {h}")
        ax.set_xlabel("Key / Source")
        ax.set_ylabel("Query / Target")
        
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"attention_layer_{layer_idx}.png"))
    print(f"Saved heatmap to {out_dir}/attention_layer_{layer_idx}.png")
    plt.close()

def compute_attention_entropy(attn_probs):
    """
    attn_probs: (h, T, T)
    Returns entropy per head (h) averaged over queries T.
    """
    # Add epsilon to avoid log(0)
    eps = 1e-12
    # entropy: -sum(p * log(p)) over keys
    entropy = -np.sum(attn_probs * np.log(attn_probs + eps), axis=-1) # (h, T)
    # Average over T
    avg_entropy = np.mean(entropy, axis=-1) # (h,)
    return avg_entropy

def compute_mean_attention_distance(attn_probs):
    """
    attn_probs: (h, T, T)
    """
    h, T, _ = attn_probs.shape
    # distance matrix |i - j|
    positions = np.arange(T)
    # shape: (T, T)
    dist_matrix = np.abs(positions[:, None] - positions[None, :])
    
    # distance * prob
    weighted_dist = attn_probs * dist_matrix[None, :, :] # (h, T, T)
    
    # sum over keys, average over queries
    mean_dist = np.mean(np.sum(weighted_dist, axis=-1), axis=-1) # (h,)
    return mean_dist

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to ckpt_best.pt")
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to tokenizer.model")
    parser.add_argument("--prompt", type=str, required=True, help="Input sentence for analysis")
    parser.add_argument("--out_dir", type=str, default="attention_plots", help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()

    # Load tokenizer
    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)

    # Load model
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

    # Process prompt
    input_ids = sp.encode(args.prompt, out_type=int)
    tokens = [sp.id_to_piece(idx) for idx in input_ids]
    
    # Forward pass with attention
    x = torch.tensor([input_ids], dtype=torch.long).to(device)
    with torch.no_grad():
        _, _, attentions = model(x, return_attention=True)
        
    print(f"Sequence length: {len(tokens)}")
    
    # Plot early and late layer
    # For a 6-layer model, layer 0 is early, layer 5 is late.
    plot_attention_heatmaps(attentions, tokens, layer_idx=0, head_idxs=[0, 1, 2], out_dir=args.out_dir)
    plot_attention_heatmaps(attentions, tokens, layer_idx=config.n_layers-1, head_idxs=[0, 1, 2], out_dir=args.out_dir)
    
    # Analyze Entropy and Distance
    print("\n--- Attention Analysis ---")
    for l_idx, attn_tensor in enumerate(attentions):
        attn_matrix = attn_tensor[0].detach().cpu().numpy() # (h, T, T)
        entropy = compute_attention_entropy(attn_matrix)
        distance = compute_mean_attention_distance(attn_matrix)
        
        print(f"\nLayer {l_idx}:")
        for h_idx in range(config.n_heads):
            print(f"  Head {h_idx} -> Entropy: {entropy[h_idx]:.3f} | Mean Distance: {distance[h_idx]:.3f}")

if __name__ == '__main__':
    main()
