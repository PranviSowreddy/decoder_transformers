import math
import torch
import torch.nn as nn
from torch.nn import functional as F

class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.d_model % config.n_heads == 0
        
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.d_k = config.d_model // config.n_heads
        
        # Projections for Q, K, V
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        
        # Output projection
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        
        # Causal mask creation (upper triangular)
        # Register as a buffer so it is moved to the correct device automatically
        mask = torch.triu(torch.ones(config.max_seq_len, config.max_seq_len), diagonal=1).bool()
        self.register_buffer("mask", mask)

    def forward(self, x, return_attention=False):
        """
        Forward pass for the multi-head attention.
        Args:
            x (torch.Tensor): Input tensor of shape (B, T, d_model)
            return_attention (bool): If True, returns the attention probabilities alongside the output.
        Returns:
            torch.Tensor: Output tensor of shape (B, T, d_model).
            (Optional) torch.Tensor: Attention probabilities of shape (B, h, T, T).
        """
        B, T, d = x.size() # Batch, Time, d_model
        
        # Project queries, keys, and values
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape to (B, h, T, d_k)
        # We explicitly transpose so that the sequence length (T) is in the 3rd dimension
        # and the attention will be computed over the last two dimensions (T, d_k)
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        
        # Scaled dot-product attention
        # Q * K^T / sqrt(d_k)
        # Why scale by 1/sqrt(d_k)? Dot products grow large in magnitude as dimension increases,
        # pushing softmax into regions with extremely small gradients. Scaling normalizes the variance.
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply causal mask: positions cannot attend to future positions
        # We replace the True values in the mask (upper triangular part) with -infinity
        # The mask is sliced to the actual sequence length T
        causal_mask = self.mask[:T, :T]
        scores = scores.masked_fill(causal_mask, float('-inf'))
        
        # Attention probabilities
        attn_probs = F.softmax(scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)
        
        # Multiply by values
        # Shape: (B, h, T, d_k)
        context = torch.matmul(attn_probs, v)
        
        # Concatenate heads
        # We transpose back to (B, T, h, d_k) and then contiguous & view to (B, T, d_model)
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)
        
        # Final output projection
        out = self.resid_dropout(self.o_proj(context))
        
        if return_attention:
            return out, attn_probs
        return out

class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.d_model, config.d_ff)
        # Using GELU as a standard non-linearity for modern Transformers
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(config.d_ff, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        """
        Forward pass for the feed-forward network.
        Args:
            x (torch.Tensor): Input tensor of shape (B, T, d_model)
        Returns:
            torch.Tensor: Output tensor of shape (B, T, d_model)
        """
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Pre-norm architecture is generally more stable for deep networks because
        # the gradients flow directly through the residual connection unhindered by LayerNorm.
        self.ln_1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        
        self.ln_2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x, return_attention=False):
        """
        Forward pass for a single Transformer block.
        Args:
            x (torch.Tensor): Input tensor of shape (B, T, d_model)
            return_attention (bool): If True, returns the attention probabilities.
        Returns:
            torch.Tensor: Output tensor of shape (B, T, d_model).
            (Optional) torch.Tensor: Attention probabilities of shape (B, h, T, T).
        """
        # Residual connection around the pre-normalized attention
        if return_attention:
            attn_out, attn_probs = self.attn(self.ln_1(x), return_attention=True)
            x = x + attn_out
            x = x + self.ffn(self.ln_2(x))
            return x, attn_probs
        else:
            x = x + self.attn(self.ln_1(x))
            x = x + self.ffn(self.ln_2(x))
            return x

class TransformerLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Input representation
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        # Using learned absolute positional embeddings
        # Constraint: The model cannot handle sequences longer than max_seq_len (e.g., 1024)
        # because we don't have embeddings for positions > max_seq_len.
        # use_pos_emb=False is the bonus ablation: no positional signal is injected at all,
        # so self-attention is fully permutation-invariant (see report/ablation for what breaks).
        self.use_pos_emb = getattr(config, 'use_pos_emb', True)
        if self.use_pos_emb:
            self.position_embedding = nn.Embedding(config.max_seq_len, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        
        # Final layer normalization
        self.ln_f = nn.LayerNorm(config.d_model)
        
        # Output projection to vocabulary size
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        
        # Weight tying: Using the same weights for input embedding and output projection
        # This saves parameters (vocab_size * d_model) and helps regularize the model,
        # since the representations of tokens in the output space should be similar to their input representations.
        if getattr(config, 'tie_weights', True):
            self.lm_head.weight = self.token_embedding.weight
            
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        Initializes weights of the model.
        Args:
            module (nn.Module): The module to initialize.
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, input_ids, targets=None, return_attention=False):
        """
        Forward pass of the full language model.
        Args:
            input_ids (torch.Tensor): Input token IDs of shape (B, T)
            targets (torch.Tensor, optional): Target token IDs for CLM training. Shape (B, T).
            return_attention (bool): If True, returns attention probabilities for all layers.
        Returns:
            torch.Tensor: Logits of shape (B, T, vocab_size).
            torch.Tensor: Cross entropy loss (if targets are provided), else None.
            (Optional) list[torch.Tensor]: List of attention probabilities from each block.
        """
        B, T = input_ids.size()
        assert T <= self.config.max_seq_len, f"Sequence length {T} exceeds maximum {self.config.max_seq_len}"

        # Embeddings
        tok_emb = self.token_embedding(input_ids)
        if self.use_pos_emb:
            # Create position IDs (0, 1, 2, ..., T-1)
            device = input_ids.device
            pos_ids = torch.arange(0, T, dtype=torch.long, device=device).unsqueeze(0)
            pos_emb = self.position_embedding(pos_ids)
            x = self.emb_dropout(tok_emb + pos_emb)
        else:
            # Ablation: no positional signal at all. Every position's input
            # representation depends only on its token id, so self-attention
            # (which is itself permutation-equivariant) has no way to tell
            # positions apart -- the model can only use token identity/content,
            # not order, to form its representations.
            x = self.emb_dropout(tok_emb)
        
        # Pass through blocks
        all_attentions = []
        for block in self.blocks:
            if return_attention:
                x, attn_probs = block(x, return_attention=True)
                all_attentions.append(attn_probs)
            else:
                x = block(x)
                
        # Final norm
        x = self.ln_f(x)
        
        # Logits
        logits = self.lm_head(x) # (B, T, vocab_size)
        
        loss = None
        if targets is not None:
            # Causal Language Modeling objective
            # We flatten the batch and sequence dimensions for cross entropy
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
            
        if return_attention:
            return logits, loss, all_attentions
            
        return logits, loss

    def get_num_params(self):
        """Return the number of trainable parameters."""
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return n_params

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate sequence of tokens based on the input prefix.
        idx: (B, T) sequence of initial tokens
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop the sequence to max_seq_len if it exceeds it
            idx_cond = idx if idx.size(1) <= self.config.max_seq_len else idx[:, -self.config.max_seq_len:]
            
            # Forward pass
            logits, _ = self(idx_cond)
            
            # Get logits at the final step
            logits = logits[:, -1, :] # (B, vocab_size)
            
            if temperature == 0.0: # Greedy
                idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Apply temperature
                logits = logits / temperature
                
                # Optional top_k sampling
                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float('Inf')
                    
                # Convert to probabilities and sample
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
                
            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)
            
        return idx
