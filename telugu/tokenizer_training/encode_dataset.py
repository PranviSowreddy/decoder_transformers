import os
import json
import argparse
import numpy as np
import sentencepiece as spm
from tqdm import tqdm

def encode_dataset(input_jsonl, output_bin, sp_model_path):
    """
    Reads a JSONL file, tokenizes the 'text' field using a trained SentencePiece model,
    and appends the integer token IDs into a flat binary array (.bin) for pre-training.
    """
    print(f"\n--- Encoding {os.path.basename(input_jsonl)} ---")
    
    # Load the frozen tokenizer
    try:
        sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    except Exception as e:
        print(f"Failed to load tokenizer model {sp_model_path}: {e}")
        return
        
    # We use uint16 because our vocabulary size is 10,000.
    # uint16 handles up to 65,535, so it's perfectly safe and halves our disk usage compared to int32.
    dtype = np.uint16
    
    tokens_buffer = []
    total_tokens_written = 0
    total_documents = 0
    
    print(f"Outputting to {output_bin} as {dtype.__name__}")
    
    with open(output_bin, 'wb') as f_out:
        with open(input_jsonl, 'r', encoding='utf-8') as f_in:
            for line in tqdm(f_in, desc="Tokenizing"):
                try:
                    record = json.loads(line)
                    text = record.get('text', '')
                    if not text:
                        continue
                        
                    # Encode string -> integer IDs
                    token_ids = sp.encode(text)
                    
                    # Append EOS token to separate distinct documents
                    token_ids.append(sp.eos_id())
                    
                    tokens_buffer.extend(token_ids)
                    total_documents += 1
                    
                    # Flush to disk in 1,000,000 token chunks to prevent RAM overflow
                    if len(tokens_buffer) >= 1_000_000:
                        array = np.array(tokens_buffer, dtype=dtype)
                        f_out.write(array.tobytes())
                        total_tokens_written += len(tokens_buffer)
                        tokens_buffer.clear()
                        
                except Exception as e:
                    continue
                    
            # Flush the remaining tokens
            if tokens_buffer:
                array = np.array(tokens_buffer, dtype=dtype)
                f_out.write(array.tobytes())
                total_tokens_written += len(tokens_buffer)
                tokens_buffer.clear()
                
    print(f"Done! Successfully wrote {total_tokens_written:,} tokens from {total_documents:,} documents to {output_bin}")


def main():
    parser = argparse.ArgumentParser(description="Encode text datasets into binary token arrays.")
    parser.add_argument("--data_dir", required=True, help="Directory containing train.jsonl, val.jsonl, test.jsonl")
    parser.add_argument("--sp_model", required=True, help="Path to the trained SentencePiece .model file")
    args = parser.parse_args()
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        input_file = os.path.join(args.data_dir, f"{split}.jsonl")
        output_file = os.path.join(args.data_dir, f"{split}.bin")
        
        if os.path.exists(input_file):
            encode_dataset(input_file, output_file, args.sp_model)
        else:
            print(f"Warning: {input_file} not found. Skipping {split} split.")

if __name__ == '__main__':
    main()
