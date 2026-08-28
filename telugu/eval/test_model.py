import torch
import sys; import os; sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from configs.config import ModelConfig
from model.model import TransformerLM

config = ModelConfig()
model = TransformerLM(config)

print(f"Number of trainable parameters: {model.get_num_params() / 1e6:.2f}M")

# Test forward pass
B, T = 2, 10
input_ids = torch.randint(0, config.vocab_size, (B, T))
targets = torch.randint(0, config.vocab_size, (B, T))

model.eval()

logits, loss, attentions = model(input_ids, targets, return_attention=True)

print(f"Logits shape: {logits.shape}")
print(f"Loss: {loss.item():.4f}")
print(f"Number of attention layers returned: {len(attentions)}")
print(f"Shape of first attention layer matrix: {attentions[0].shape}")

print("Checking causal mask effect...")
# Verify causal mask (changing token 1 should not affect logits at token 0)
input_ids_2 = input_ids.clone()
input_ids_2[0, 1] = (input_ids[0, 1] + 1) % config.vocab_size

logits_2, _ = model(input_ids_2)
diff = (logits_2[0, 0, :] - logits[0, 0, :]).abs().sum().item()
print(f"Difference in logits at position 0 when changing token 1: {diff}")
assert diff == 0.0, "Causal mask failed, future token affected past prediction!"
print("Causal mask works correctly!")
