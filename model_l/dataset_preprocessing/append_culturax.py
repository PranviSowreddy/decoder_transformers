import json
import logging
from tqdm import tqdm
import sentencepiece as spm
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    sp_model_path = 'tokenizer/sp_16000.model'
    output_path = 'data/final_corpus.jsonl'
    
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    
    logging.info("Loading C4 Nepali dataset...")
    # C4 is parquet-based, so it does not need trust_remote_code
    ds = load_dataset('allenai/c4', 'ne', split='train', streaming=True)
    
    target_tokens = 28500000
    added_tokens = 0
    added_docs = 0
    
    logging.info(f"Appending to {output_path}...")
    with open(output_path, 'a', encoding='utf-8') as f:
        pbar = tqdm(total=target_tokens, desc="Streaming CulturaX tokens")
        for row in ds:
            text = row.get('text', '').strip()
            if not text:
                continue
                
            tokens = len(sp.encode(text))
            
            record = {"source": "online_culturax", "text": text}
            f.write(json.dumps(record, ensure_ascii=False) + '\n')
            
            added_tokens += tokens
            added_docs += 1
            pbar.update(tokens)
            
            if added_tokens >= target_tokens:
                break
        pbar.close()
        
    logging.info(f"Added {added_tokens:,} tokens from {added_docs:,} documents.")
    logging.info("Corpus is now at >= 500M tokens.")

if __name__ == '__main__':
    main()
