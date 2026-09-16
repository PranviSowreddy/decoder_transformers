"""
Phase 3 attention analysis: pretrained vs. finetuned (Model H / Telugu).

Reuses the Phase 2 attention toolkit (entropy, mean attention distance,
heatmaps) from attention_analysis.py, but runs it on a comparative-reasoning
prompt through both the Phase 2 pretrained checkpoint and the Phase 3
finetuned checkpoint, so the two attention patterns are directly comparable
head-for-head and layer-for-layer.
"""
import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import sentencepiece as spm

# Use a font with Telugu glyph coverage so heatmap tick labels (Telugu tokens)
# render correctly instead of missing-glyph boxes.
plt.rcParams['font.family'] = 'Telugu Sangam MN'

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import ModelConfig
from model.model import TransformerLM
from eval.attention_analysis import compute_attention_entropy, compute_mean_attention_distance


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = ModelConfig(**checkpoint["config"])
    model = TransformerLM(config)
    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, config


def plot_side_by_side(attn_pre, attn_post, tokens, layer_idx, head_idx, out_dir, tag):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, attn, title in [(axes[0], attn_pre, "Pretrained"), (axes[1], attn_post, "Finetuned")]:
        sns.heatmap(attn, xticklabels=tokens, yticklabels=tokens, cmap="viridis", ax=ax, square=True, cbar=True)
        ax.set_title(f"{title} — Layer {layer_idx}, Head {head_idx}")
        ax.set_xlabel("Key / Source")
        ax.set_ylabel("Query / Target")
    plt.tight_layout()
    path = os.path.join(out_dir, f"{tag}_layer{layer_idx}_head{head_idx}.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    lang_dir = os.path.dirname(here)
    parser.add_argument("--tokenizer", type=str, default=os.path.join(lang_dir, "tokenizer_model", "sp_10000.model"))
    parser.add_argument("--pretrained_checkpoint", type=str, default=os.path.join(lang_dir, "checkpoints", "ckpt_best.pt"))
    parser.add_argument("--finetuned_checkpoint", type=str, default=os.path.join(lang_dir, "checkpoints", "ckpt_finetuned_best.pt"))
    parser.add_argument("--prompt", type=str, default="రాము వయస్సు నలభై సంవత్సరాలు సీత వయస్సు ఇరవై ఐదు సంవత్సరాలు వీరిద్దరిలో వయస్సు ఎక్కువగా ఉన్నవారు ఎవరు\nసమాధానం")
    parser.add_argument("--out_dir", type=str, default=os.path.join(lang_dir, "reports", "attention_plots_finetune_h"))
    parser.add_argument("--tag", type=str, default="reasoning")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = get_device()

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)

    input_ids = sp.encode(args.prompt, out_type=int)
    tokens = [sp.id_to_piece(i) for i in input_ids]
    x = torch.tensor([input_ids], dtype=torch.long, device=device)

    model_pre, config = load_model(args.pretrained_checkpoint, device)
    model_post, _ = load_model(args.finetuned_checkpoint, device)

    with torch.no_grad():
        _, _, attn_pre = model_pre(x, return_attention=True)
        _, _, attn_post = model_post(x, return_attention=True)

    layers_to_plot = [0, config.n_layers - 1]
    heads_to_plot = [0, 1, 2]

    summary = {"pretrained": {}, "finetuned": {}}
    for layer_idx in range(config.n_layers):
        pre_matrix = attn_pre[layer_idx][0].detach().cpu().numpy()   # (h, T, T)
        post_matrix = attn_post[layer_idx][0].detach().cpu().numpy()

        pre_entropy = compute_attention_entropy(pre_matrix)
        post_entropy = compute_attention_entropy(post_matrix)
        pre_dist = compute_mean_attention_distance(pre_matrix)
        post_dist = compute_mean_attention_distance(post_matrix)

        summary["pretrained"][layer_idx] = {"entropy": pre_entropy.tolist(), "mean_distance": pre_dist.tolist()}
        summary["finetuned"][layer_idx] = {"entropy": post_entropy.tolist(), "mean_distance": post_dist.tolist()}

        if layer_idx in layers_to_plot:
            for head_idx in heads_to_plot:
                plot_side_by_side(pre_matrix[head_idx], post_matrix[head_idx], tokens, layer_idx, head_idx, args.out_dir, args.tag)

    print("\n--- Pretrained vs Finetuned Attention Summary (entropy / mean distance per layer, averaged over heads) ---")
    for layer_idx in range(config.n_layers):
        pre_e = np.mean(summary["pretrained"][layer_idx]["entropy"])
        post_e = np.mean(summary["finetuned"][layer_idx]["entropy"])
        pre_d = np.mean(summary["pretrained"][layer_idx]["mean_distance"])
        post_d = np.mean(summary["finetuned"][layer_idx]["mean_distance"])
        print(f"Layer {layer_idx}: entropy {pre_e:.3f} -> {post_e:.3f} | mean distance {pre_d:.3f} -> {post_d:.3f}")

    with open(os.path.join(args.out_dir, "attention_comparison_summary.json"), "w", encoding="utf-8") as f:
        json.dump({"prompt": args.prompt, "tokens": tokens, "summary": summary}, f, ensure_ascii=False, indent=2)
    print(f"\nWrote comparison summary to {args.out_dir}/attention_comparison_summary.json")


if __name__ == "__main__":
    main()
