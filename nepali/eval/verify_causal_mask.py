import torch
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.config import ModelConfig
from model.model import TransformerLM

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def main():
    print("=== Empirical Causal Mask Verification ===")
    device = get_device()
    
    # Initialize a dummy model
    config = ModelConfig()
    model = TransformerLM(config)
    model.to(device)
    model.eval()
    
    # Create a dummy sequence of tokens (Batch=1, Time=5)
    sequence_A = torch.tensor([[10, 20, 30, 40, 50]], dtype=torch.long).to(device)
    
    # Create a second sequence where we change token t+1 (the last token)
    # Token at index 3 is unchanged (40). Token at index 4 is changed from 50 to 999.
    sequence_B = torch.tensor([[10, 20, 30, 40, 999]], dtype=torch.long).to(device)
    
    with torch.no_grad():
        logits_A, _ = model(sequence_A)
        logits_B, _ = model(sequence_B)
        
    # We want to check if the logits at position t (index 3) are affected by changing token t+1 (index 4)
    logits_A_at_t = logits_A[0, 3, :]
    logits_B_at_t = logits_B[0, 3, :]
    
    difference = torch.max(torch.abs(logits_A_at_t - logits_B_at_t)).item()
    
    print(f"Sequence A: {sequence_A.tolist()[0]}")
    print(f"Sequence B: {sequence_B.tolist()[0]}")
    print(f"Max difference in logits at position 3 (t): {difference}")
    
    if difference < 1e-5:
        print("✅ SUCCESS: The model cannot see the future. Changing token t+1 did not affect logits at position t.")
    else:
        print("❌ FAIL: Information leaked from the future!")

if __name__ == '__main__':
    main()
