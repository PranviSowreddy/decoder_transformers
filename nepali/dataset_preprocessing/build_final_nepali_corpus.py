import os
import sys
import json
import logging
import argparse
from tqdm import tqdm
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def count_words(text):
    return len(text.split())

def main():
    parser = argparse.ArgumentParser(description="Build Final Nepali Corpus")
    parser.add_argument("--manual_input", required=True, help="Path to cleaned manual Nepali corpus (.txt)")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--target_total_words", type=int, default=500_000_000, help="Target word count")
    args = parser.parse_args()

    total_words = 0
    total_docs = 0
    
    with open(args.output, 'w', encoding='utf-8') as fout:
        
        logging.info(f"Reading Manual Data: {args.manual_input}")
        with open(args.manual_input, 'r', encoding='utf-8') as fin:
            for line in fin:
                text = line.strip()
                if not text:
                    continue
                words = count_words(text)
                
                record = {"text": text, "source": "manual"}
                fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                
                total_words += words
                total_docs += 1
                
                if total_words >= args.target_total_words:
                    break
        
        logging.info(f"Manual Phase Complete. Tokens: {total_words:,}")
        
        if total_words < args.target_total_words:
            logging.info("Streaming from Hugging Face (ai4bharat/Sangraha) to reach 500M target...")
            # Stream the 'nep' split directly
            dataset = load_dataset("ai4bharat/Sangraha", "unverified", split="nep", streaming=True)
            
            for item in dataset:
                text = item['text'].strip()
                if not text:
                    continue
                
                words = count_words(text)
                
                record = {"text": text, "source": "online_ai4bharat"}
                fout.write(json.dumps(record, ensure_ascii=False) + '\n')
                
                total_words += words
                total_docs += 1
                
                if total_words >= args.target_total_words:
                    logging.info("Target 500M total words reached!")
                    break
        
    logging.info("================ FINAL REPORT ================")
    logging.info(f"Total Documents:     {total_docs:,}")
    logging.info(f"Total Words:         {total_words:,}")
    logging.info(f"Output saved to:     {args.output}")

if __name__ == '__main__':
    main()
