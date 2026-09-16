"""
Reasoning finetuning for Model H (Telugu).

Starts from the Phase 2 pretrained checkpoint, keeps the Phase 1 tokenizer and
vocabulary fixed, and continues training with the same causal language
modeling objective (model/model.py is reused unchanged). The only difference
from pretraining is *which tokens contribute to the loss*: for each example
"<premises + question>\\n<answer marker><answer>", we mask out every position
that predicts a prompt token (target = -1, the same ignore_index already used
by TransformerLM.forward) and only supervise the tokens that predict the
answer (and the EOS token that follows it). This teaches the model to produce
the answer without wasting gradient on re-deriving the (fixed) prompt text.

Checkpoints are saved in the same resume-capable format as pretraining: model
weights, optimizer state, scheduler info, step number, and config.
"""
import os
import sys
import json
import argparse
import random

import torch
import torch.optim as optim
import sentencepiece as spm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import ModelConfig
from model.model import TransformerLM


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_jsonl(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


class ReasoningDataset:
    """Tokenizes (prompt, answer) pairs and builds loss-masked LM targets."""

    def __init__(self, examples, sp_model):
        self.sp = sp_model
        self.eos_id = sp_model.eos_id()
        self.data = [self._encode(ex) for ex in examples]

    def _encode(self, ex):
        context_ids = self.sp.encode(ex["prompt"], out_type=int)
        answer_ids = self.sp.encode(ex["answer"], out_type=int)
        full_ids = context_ids + answer_ids + [self.eos_id]

        input_ids = full_ids[:-1]
        target_ids = [-1] * len(input_ids)
        # Supervise from the last context token (predicts the first answer
        # token) through the token that predicts EOS.
        for i in range(len(context_ids) - 1, len(full_ids) - 1):
            target_ids[i] = full_ids[i + 1]
        return input_ids, target_ids

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def collate_batch(batch, pad_id, device):
    max_len = max(len(x[0]) for x in batch)
    B = len(batch)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    target_ids = torch.full((B, max_len), -1, dtype=torch.long)
    for i, (inp, tgt) in enumerate(batch):
        input_ids[i, :len(inp)] = torch.tensor(inp, dtype=torch.long)
        target_ids[i, :len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    return input_ids.to(device), target_ids.to(device)


def iterate_batches(dataset, batch_size, pad_id, device, rng, shuffle):
    order = list(range(len(dataset)))
    if shuffle:
        rng.shuffle(order)
    for i in range(0, len(order), batch_size):
        idxs = order[i:i + batch_size]
        batch = [dataset[j] for j in idxs]
        yield collate_batch(batch, pad_id, device)


@torch.no_grad()
def estimate_val_loss(model, val_dataset, batch_size, pad_id, device):
    model.eval()
    losses = []
    for x, y in iterate_batches(val_dataset, batch_size, pad_id, device, random.Random(0), shuffle=False):
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses) if losses else float("inf")


def strip_compile_prefix(state_dict):
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    return state_dict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    lang_dir = os.path.dirname(here)
    parser.add_argument("--config", type=str, default=os.path.join(lang_dir, "configs", "config.json"))
    parser.add_argument("--tokenizer", type=str, default=os.path.join(lang_dir, "tokenizer_model", "sp_10000.model"))
    parser.add_argument("--pretrained_checkpoint", type=str, default=os.path.join(lang_dir, "checkpoints", "ckpt_best.pt"))
    parser.add_argument("--data_dir", type=str, default=os.path.join(here, "data"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(lang_dir, "checkpoints"))
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None, help="Path to a finetuning checkpoint (.pt) to resume from")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    device = get_device()
    print(f"Using device: {device}")

    with open(args.config, "r") as f:
        config_dict = json.load(f)
    config = ModelConfig(**config_dict)

    sp = spm.SentencePieceProcessor()
    sp.load(args.tokenizer)
    pad_id = sp.pad_id() if sp.pad_id() >= 0 else 0

    train_examples = load_jsonl(os.path.join(args.data_dir, "train.jsonl"))
    val_examples = load_jsonl(os.path.join(args.data_dir, "val.jsonl"))
    train_dataset = ReasoningDataset(train_examples, sp)
    val_dataset = ReasoningDataset(val_examples, sp)
    print(f"Reasoning train examples: {len(train_dataset)} | val examples: {len(val_dataset)}")

    model = TransformerLM(config)
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    epoch_start = 0
    step = 0
    best_val_loss = float("inf")

    if args.resume is not None:
        print(f"Resuming finetuning from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(strip_compile_prefix(checkpoint["model"]))
        optimizer.load_state_dict(checkpoint["optimizer"])
        epoch_start = checkpoint["epoch"] + 1
        step = checkpoint["iter_num"]
        best_val_loss = checkpoint["best_val_loss"]
        print(f"Resumed at epoch {epoch_start}, step {step}, best_val_loss {best_val_loss:.4f}")
    else:
        print(f"Loading pretrained checkpoint: {args.pretrained_checkpoint}")
        checkpoint = torch.load(args.pretrained_checkpoint, map_location=device)
        model.load_state_dict(strip_compile_prefix(checkpoint["model"]))
        pretrained_val_loss = estimate_val_loss(model, val_dataset, args.batch_size, pad_id, device)
        print(f"Zero-shot (pretrained) reasoning val loss: {pretrained_val_loss:.4f}")

    log_path = os.path.join(here, "logs.txt")
    log_file = open(log_path, "a")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    log(f"=== Finetuning run: epochs={args.epochs}, batch_size={args.batch_size}, lr={args.learning_rate} ===")

    for epoch in range(epoch_start, args.epochs):
        for x, y in iterate_batches(train_dataset, args.batch_size, pad_id, device, rng, shuffle=True):
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            if step % 20 == 0:
                log(f"epoch {epoch} step {step}: train loss {loss.item():.4f}")
            step += 1

        val_loss = estimate_val_loss(model, val_dataset, args.batch_size, pad_id, device)
        log(f"epoch {epoch} step {step}: val loss {val_loss:.4f}")

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": {"type": "constant_lr", "learning_rate": args.learning_rate},
            "epoch": epoch,
            "iter_num": step,
            "best_val_loss": min(val_loss, best_val_loss),
            "config": config_dict,
        }
        # Only keep one resumable "last" checkpoint (overwritten each epoch) plus
        # the best-val-loss checkpoint, so disk I/O doesn't dominate finetuning
        # time the way per-epoch snapshots would for a ~300MB checkpoint.
        torch.save(checkpoint, os.path.join(args.out_dir, "ckpt_finetuned_last.pt"))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, os.path.join(args.out_dir, "ckpt_finetuned_best.pt"))
            log(f"saved new best finetuned checkpoint (val loss {best_val_loss:.4f})")

    log_file.close()


if __name__ == "__main__":
    main()
