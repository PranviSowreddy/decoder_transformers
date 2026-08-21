import os
import sys
import json
import hashlib
import argparse
import logging
import re
import string
import fasttext
from tqdm import tqdm
from datasketch import MinHash, MinHashLSH
import sentencepiece as spm
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def is_nepali(text, model, threshold=0.3):
    text = text.replace('\n', ' ')
    predictions = model.predict(text, k=1)
    if predictions[0][0] == '__label__ne' and predictions[1][0] >= threshold:
        return True
    return False

def check_heuristics(text):
    words = text.split()
    if len(words) < 5:
        return False, "too_short"
    if len(text) > 100000:
        return False, "too_long"
    punctuation = set(string.punctuation)
    symbol_count = sum(1 for c in text if c in punctuation)
    if symbol_count / max(1, len(text)) > 0.35:
        return False, "high_symbol_ratio"
    unique_words = set(words)
    if len(words) > 20 and len(unique_words) / len(words) < 0.1:
        return False, "highly_repetitive"
    return True, ""

def get_minhash(text, num_perm=64):
    m = MinHash(num_perm=num_perm)
    for word in text.split():
        m.update(word.encode('utf8'))
    return m

def main():
    parser = argparse.ArgumentParser(description="Build Final Nepali Corpus")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--sp_model", required=True, help="Path to SentencePiece model (.model)")
    parser.add_argument("--target_total_tokens", type=int, default=500_000_000, help="Target SP tokens")
    parser.add_argument("--jaccard_threshold", type=float, default=0.9, help="Jaccard similarity threshold for LSH")
    parser.add_argument("--num_perm", type=int, default=64, help="MinHash permutations")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing output file")
    parser.add_argument("--fasttext_model", required=False, default=None, help="Path to lid.176.bin")
    args = parser.parse_args()

    logging.info(f"Target Total Tokens: {args.target_total_tokens:,}")

    try:
        sp = spm.SentencePieceProcessor(model_file=args.sp_model)
    except Exception as e:
        logging.error(f"Failed to load SentencePiece model: {e}")
        sys.exit(1)

    ft_model = None
    if args.fasttext_model:
        logging.info("Loading FastText Model...")
        fasttext.FastText.eprint = lambda x: None
        ft_model = fasttext.load_model(args.fasttext_model)

    exact_hashes = set()
    lsh = MinHashLSH(threshold=args.jaccard_threshold, num_perm=args.num_perm)
    
    stats = {
        'manual_docs': 0, 'manual_tokens': 0, 'manual_exact_dup': 0, 'manual_near_dup': 0,
        'online_docs': 0, 'online_tokens': 0, 'online_exact_dup': 0, 'online_near_dup': 0,
        'online_lang_filtered': 0, 'online_heuristic_filtered': 0
    }
    
    manual_files = [
        'nepali_corpus_100k.jsonl',
        'nepali_raw_combined.txt',
        'nepali_raw_combined_v2.txt',
        'nepali_raw_combined_v3.txt',
        'nepali_spider_3.txt',
        'raw_manual_ocr.txt'
    ]
    base_dir = '../../data/raw_data'

    doc_id = 0
    file_mode = 'w'

    if args.resume and os.path.exists(args.output):
        logging.info(f"Resuming from {args.output}... Rebuilding deduplication state.")
        with open(args.output, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Rebuilding State"):
                try:
                    record = json.loads(line)
                    text = record.get('text', '')
                    source = record.get('source', '')
                    if not text: continue
                    
                    tokens = len(sp.encode(text))
                    if source == 'manual':
                        stats['manual_tokens'] += tokens
                        stats['manual_docs'] += 1
                    elif source == 'online_sourced':
                        stats['online_tokens'] += tokens
                        stats['online_docs'] += 1
                        
                    h = hashlib.md5(text.encode('utf-8')).hexdigest()
                    exact_hashes.add(h)
                    m = get_minhash(text, num_perm=args.num_perm)
                    lsh.insert(str(doc_id), m)
                    doc_id += 1
                except Exception:
                    continue
        logging.info(f"Resumed State: {stats['manual_tokens']:,} manual tokens, {stats['online_tokens']:,} online tokens.")
        file_mode = 'a'

    with open(args.output, file_mode, encoding='utf-8') as fout:
        logging.info("Processing Manual Corpus...")
        pbar_manual = tqdm(initial=stats['manual_tokens'], desc="Manual Corpus (Tokens)", unit="tk")
        
        for mfile in manual_files:
            path = os.path.join(base_dir, mfile)
            if not os.path.exists(path):
                logging.warning(f"File {path} not found. Skipping.")
                continue
                
            with open(path, 'r', encoding='utf-8', errors='ignore') as fin:
                for line in fin:
                    if mfile.endswith('.jsonl'):
                        try:
                            record = json.loads(line)
                            text = record.get('text', '').strip()
                        except:
                            continue
                    else:
                        text = line.strip()
                        
                    if not text: continue
                        
                    h = hashlib.md5(text.encode('utf-8')).hexdigest()
                    if h in exact_hashes:
                        stats['manual_exact_dup'] += 1
                        continue
                        
                    m = get_minhash(text, num_perm=args.num_perm)
                    if lsh.query(m):
                        stats['manual_near_dup'] += 1
                        continue
                        
                    exact_hashes.add(h)
                    lsh.insert(str(doc_id), m)
                    doc_id += 1
                    
                    tokens = len(sp.encode(text))
                    stats['manual_tokens'] += tokens
                    stats['manual_docs'] += 1
                    pbar_manual.update(tokens)
                    
                    out_record = {"source": "manual", "text": text}
                    fout.write(json.dumps(out_record, ensure_ascii=False) + '\n')
                    
                    if stats['manual_tokens'] + stats['online_tokens'] >= args.target_total_tokens:
                        break
            if stats['manual_tokens'] + stats['online_tokens'] >= args.target_total_tokens:
                break
        pbar_manual.close()

        if stats['manual_tokens'] + stats['online_tokens'] < args.target_total_tokens:
            logging.info("Processing Online Corpus (mc4 / ne)...")
            try:
                logging.getLogger("datasets").setLevel(logging.ERROR)
                ds = load_dataset('mc4', 'ne', split='train', streaming=True, trust_remote_code=True)
                
                pbar_online = tqdm(initial=stats['online_tokens'], desc="Online Corpus (Tokens)", unit="tk")
                for row in ds:
                    if stats['manual_tokens'] + stats['online_tokens'] >= args.target_total_tokens:
                        break
                        
                    text = row.get('text', '').strip()
                    if not text: continue
                        
                    if ft_model is not None:
                        if not is_nepali(text, ft_model):
                            stats['online_lang_filtered'] += 1
                            continue
                            
                        passed, reason = check_heuristics(text)
                        if not passed:
                            stats['online_heuristic_filtered'] += 1
                            continue
                            
                    h = hashlib.md5(text.encode('utf-8')).hexdigest()
                    if h in exact_hashes:
                        stats['online_exact_dup'] += 1
                        continue
                        
                    m = get_minhash(text, num_perm=args.num_perm)
                    if lsh.query(m):
                        stats['online_near_dup'] += 1
                        continue
                        
                    exact_hashes.add(h)
                    lsh.insert(str(doc_id), m)
                    doc_id += 1
                    
                    tokens = len(sp.encode(text))
                    stats['online_tokens'] += tokens
                    stats['online_docs'] += 1
                    pbar_online.update(tokens)
                    
                    out_record = {"source": "online_sourced", "text": text}
                    fout.write(json.dumps(out_record, ensure_ascii=False) + '\n')
                pbar_online.close()

            except Exception as e:
                logging.error(f"Error streaming Sangraha dataset: {e}")

    total_tokens = stats['manual_tokens'] + stats['online_tokens']
    total_docs = stats['manual_docs'] + stats['online_docs']
    manual_fraction = (stats['manual_tokens'] / total_tokens * 100) if total_tokens > 0 else 0
    online_fraction = (stats['online_tokens'] / total_tokens * 100) if total_tokens > 0 else 0

    report = f"""
================ FINAL CORPUS STATISTICS ================
Size:
- Total Tokens: {total_tokens:,}
- Total Documents: {total_docs:,}

Sources:
- Manual Tokens: {stats['manual_tokens']:,} (from {stats['manual_docs']:,} docs)
- Online Tokens: {stats['online_tokens']:,} (from {stats['online_docs']:,} docs)

Cleaning Steps (Deduplication & Filtering):
- Manual Exact Duplicates removed: {stats['manual_exact_dup']:,}
- Manual Near Duplicates removed:  {stats['manual_near_dup']:,}
- Online Exact Duplicates removed: {stats['online_exact_dup']:,}
- Online Near Duplicates removed:  {stats['online_near_dup']:,}
- Online Lang Filtered:            {stats['online_lang_filtered']:,}
- Online Heuristic Filtered:       {stats['online_heuristic_filtered']:,}

Manual Fraction:
- {manual_fraction:.2f}% (Online: {online_fraction:.2f}%)
=========================================================
Final combined corpus saved to: {args.output}
"""
    print(report)
    
    report_file = os.path.join(os.path.dirname(args.output), "corpus_statistics.txt")
    with open(report_file, "w", encoding="utf-8") as rf:
        rf.write(report)
    print(f"Statistics saved to {report_file}")

if __name__ == '__main__':
    main()
