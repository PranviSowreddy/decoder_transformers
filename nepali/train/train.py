import os
import time
import math
import json
import argparse
import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

import sys; import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from configs.config import ModelConfig
from model.model import TransformerLM

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def load_data(data_dir, split):
    # Load .bin files using memmap
    path = os.path.join(data_dir, f"{split}.bin")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Data file not found: {path}")
    data = np.memmap(path, dtype=np.uint16, mode='r')
    return data

def get_batch(data, batch_size, block_size, device):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, device, eval_iters):
    out = {}
    model.eval()
    for split, data in [('train', train_data), ('val', val_data)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(data, batch_size, block_size, device)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

# learning rate decay scheduler (cosine with warmup)
def get_lr(it, learning_rate, warmup_iters, lr_decay_iters, min_lr):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * it / warmup_iters
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config.json")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing train.bin and val.bin")
    parser.add_argument("--out_dir", type=str, required=True, help="Directory to save checkpoints")
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--max_iters", type=int, default=100000)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--eval_iters", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=5000)
    parser.add_argument("--learning_rate", type=float, default=6e-4)
    parser.add_argument("--warmup_iters", type=int, default=2000)
    parser.add_argument("--lr_decay_iters", type=int, default=100000)
    parser.add_argument("--min_lr", type=float, default=6e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-1)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--resume", type=str, default=None, help="Path to a checkpoint (.pt) to resume training from")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.config, 'r') as f:
        config_dict = json.load(f)
    config = ModelConfig(**config_dict)

    device = get_device()
    print(f"Using device: {device}")

    # Load data
    train_data = load_data(args.data_dir, 'train')
    val_data = load_data(args.data_dir, 'val')
    print(f"Train data size: {len(train_data):,} tokens")
    print(f"Val data size: {len(val_data):,} tokens")

    # Init model
    model = TransformerLM(config)
    model.to(device)
    print(f"Model parameters: {model.get_num_params()/1e6:.2f}M")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=args.weight_decay)

    iter_num = 0
    best_val_loss = float('inf')

    # Resume from checkpoint: restore model weights, optimizer state, and step count
    if args.resume is not None:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        iter_num = checkpoint['iter_num'] + 1
        best_val_loss = checkpoint['best_val_loss']
        print(f"Resumed at iter {iter_num}, best_val_loss {best_val_loss:.4f}")

    # Compile the model if on pytorch 2.0+ and CUDA
    if device.type == 'cuda' and hasattr(torch, 'compile'):
        print("Compiling model...")
        model = torch.compile(model)

    # save config
    with open(os.path.join(args.out_dir, 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=4)

    print("Starting training...")
    t0 = time.time()

    # tqdm renders the live bar to stderr and leaves stdout free, so the
    # periodic step/eval logs below (still printed via tqdm.write, which
    # defaults to stdout) keep flowing into `| tee logs.txt` unchanged while
    # the bar itself stays visible and in place in the notebook/terminal.
    pbar = tqdm(total=args.max_iters, initial=iter_num, desc="Training", unit="step", dynamic_ncols=True)

    while iter_num <= args.max_iters:
        # Determine learning rate
        lr = get_lr(iter_num, args.learning_rate, args.warmup_iters, args.lr_decay_iters, args.min_lr)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Evaluate and save
        if iter_num % args.eval_interval == 0 or iter_num == args.max_iters:
            losses = estimate_loss(model, train_data, val_data, args.batch_size, config.max_seq_len, device, args.eval_iters)
            tqdm.write(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}, lr {lr:.4e}")

            # Save checkpoint
            if losses['val'] < best_val_loss:
                best_val_loss = losses['val']
                checkpoint = {
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': {'current_lr': lr, 'type': 'custom_cosine_decay'},
                    'iter_num': iter_num,
                    'best_val_loss': best_val_loss,
                    'config': config_dict,
                }
                tqdm.write(f"saving checkpoint to {args.out_dir}")
                torch.save(checkpoint, os.path.join(args.out_dir, 'ckpt_best.pt'))

        if iter_num > 0 and iter_num % args.save_interval == 0:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': {'current_lr': lr, 'type': 'custom_cosine_decay'},
                'iter_num': iter_num,
                'best_val_loss': best_val_loss,
                'config': config_dict,
            }
            torch.save(checkpoint, os.path.join(args.out_dir, f'ckpt_{iter_num}.pt'))

        # Training step
        X, Y = get_batch(train_data, args.batch_size, config.max_seq_len, device)

        logits, loss = model(X, Y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        # Timing
        if iter_num % 100 == 0:
            t1 = time.time()
            dt = t1 - t0
            t0 = t1
            if iter_num > 0:
                tqdm.write(f"step {iter_num}: loss {loss.item():.4f}, time {dt*1000/100:.2f}ms/step")

        pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")
        pbar.update(1)
        iter_num += 1

    pbar.close()

if __name__ == '__main__':
    main()
