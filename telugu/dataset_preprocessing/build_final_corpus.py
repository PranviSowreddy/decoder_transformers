import os
import sys
import json
import hashlib
import argparse
import logging
import re
import string
import fasttext
# pyrefly: ignore [missing-import]
import kenlm
from tqdm import tqdm
from datasketch import MinHash, MinHashLSH
import sentencepiece as spm
from datasets import load_dataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def is_telugu(text, model, threshold=0.5):
    text = text.replace('\n', ' ')
    predictions = model.predict(text, k=1)
    if predictions[0][0] == '__label__te' and predictions[1][0] >= threshold:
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
    if symbol_count / max(1, len(text)) > 0.15:
        return False, "high_symbol_ratio"
    unique_words = set(words)
    if len(words) > 20 and len(unique_words) / len(words) < 0.2:
        return False, "highly_repetitive"
    return True, ""

def get_minhash(text, num_perm=64):
    m = MinHash(num_perm=num_perm)
    for word in text.split():
        m.update(word.encode('utf8'))
    return m

def main():
    parser = argparse.ArgumentParser(description="Build Final 80:20 Mixed Corpus")
    parser.add_argument("--output", required=True, help="Output JSONL file")
    parser.add_argument("--sp_model", required=True, help="Path to SentencePiece model (.model)")
    parser.add_argument("--target_total_tokens", type=int, default=500_000_000, help="Target SP tokens")
    parser.add_argument("--manual_ratio", type=float, default=0.2, help="Ratio of manual tokens")
    parser.add_argument("--jaccard_threshold", type=float, default=0.8, help="Jaccard similarity threshold for LSH")
    parser.add_argument("--num_perm", type=int, default=64, help="MinHash permutations")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing output file")
    parser.add_argument("--fasttext_model", required=False, default=None, help="Path to lid.176.bin")
    parser.add_argument("--kenlm_model", required=False, default=None, help="Path to KenLM model")
    parser.add_argument("--perplexity_threshold", type=float, default=30000.0, help="Perplexity cutoff")
    args = parser.parse_args()

    target_manual_tokens = int(args.target_total_tokens * args.manual_ratio)
    target_online_tokens = args.target_total_tokens - target_manual_tokens

    logging.info(f"Target Manual Tokens: {target_manual_tokens:,}")
    logging.info(f"Target Online Tokens: {target_online_tokens:,}")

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
        
    lm_model = None
    if args.kenlm_model:
        logging.info("Loading KenLM Model...")
        try:
            lm_model = kenlm.Model(args.kenlm_model)
        except Exception as e:
            logging.warning(f"Failed to load KenLM model (is it a SentencePiece model instead?). Skipping perplexity filtering. Error: {e}")
            lm_model = None

    # Global Deduplication structures
    exact_hashes = set()
    lsh = MinHashLSH(threshold=args.jaccard_threshold, num_perm=args.num_perm)
    
    stats = {
        'manual_docs': 0, 'manual_tokens': 0, 'manual_exact_dup': 0, 'manual_near_dup': 0,
        'online_docs': 0, 'online_tokens': 0, 'online_exact_dup': 0, 'online_near_dup': 0,
        'online_lang_filtered': 0, 'online_heuristic_filtered': 0, 'online_perplexity_filtered': 0
    }
    
    manual_files = [
        'telugu_corpus_cleaned.txt',
        'telugu_corpus_2_cleaned.txt',
        'telugu_corpus_3_cleaned.txt',
        'telugu_corpus_4_cleaned.txt'
    ]
    base_dir = '../../dataset_collection/telugu_spider/cleaned_data'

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
        # Step 1: Process Manual Corpus
        logging.info("Processing Manual Corpus...")
        manual_done = False
        pbar_manual = tqdm(total=target_manual_tokens, initial=stats['manual_tokens'], desc="Manual Corpus (Tokens)", unit="tk")
        
        for mfile in manual_files:
            if manual_done:
                break
                
            path = os.path.join(base_dir, mfile)
            if not os.path.exists(path):
                logging.warning(f"File {path} not found. Skipping.")
                continue
                
            with open(path, 'r', encoding='utf-8', errors='ignore') as fin:
                for line in fin:
                    if stats['manual_tokens'] >= target_manual_tokens:
                        manual_done = True
                        break
                        
                    text = line.strip()
                    if not text:
                        continue
                        
                    # Exact Match
                    h = hashlib.md5(text.encode('utf-8')).hexdigest()
                    if h in exact_hashes:
                        stats['manual_exact_dup'] += 1
                        continue
                        
                    # Near Match
                    m = get_minhash(text, num_perm=args.num_perm)
                    if lsh.query(m):
                        stats['manual_near_dup'] += 1
                        continue
                        
                    # Accepted
                    exact_hashes.add(h)
                    lsh.insert(str(doc_id), m)
                    doc_id += 1
                    
                    tokens = len(sp.encode(text))
                    stats['manual_tokens'] += tokens
                    stats['manual_docs'] += 1
                    pbar_manual.update(tokens)
                    
                    out_record = {"source": "manual", "text": text}
                    fout.write(json.dumps(out_record, ensure_ascii=False) + '\n')
        pbar_manual.close()

        # Step 2: Process Online Sourced Corpus (Sangraha)
        logging.info("Processing Online Corpus (ai4bharat/Sangraha)...")
        try:
            logging.getLogger("datasets").setLevel(logging.ERROR) # reduce spam
            ds = load_dataset('ai4bharat/Sangraha', 'verified', split='tel', streaming=True)
            
            pbar_online = tqdm(total=target_online_tokens, initial=stats['online_tokens'], desc="Online Corpus (Tokens)", unit="tk")
            for row in ds:
                if stats['online_tokens'] >= target_online_tokens:
                    break
                    
                text = row.get('text', '').strip()
                if not text:
                    continue
                    
                if ft_model is not None:
                    if not is_telugu(text, ft_model):
                        stats['online_lang_filtered'] += 1
                        continue
                        
                    # Strict Normalization (as in clean_corpus.py)
                    text = re.sub(r'[a-zA-Z0-9]', '', text)
                    text = text.translate(str.maketrans('', '', string.punctuation))
                    text = re.sub(r'\s+', ' ', text).strip()
                    if not text:
                        continue
                        
                    passed, reason = check_heuristics(text)
                    if not passed:
                        stats['online_heuristic_filtered'] += 1
                        continue
                        
                if lm_model is not None:
                    words = text.split()
                    if len(words) > 0:
                        log_prob = lm_model.score(text)
                        cross_entropy = -log_prob / len(words)
                        try:
                            perplexity = 10 ** cross_entropy
                        except OverflowError:
                            perplexity = float('inf')
                            
                        if perplexity > args.perplexity_threshold:
                            stats['online_perplexity_filtered'] += 1
                            continue
                    
                # Exact Match
                h = hashlib.md5(text.encode('utf-8')).hexdigest()
                if h in exact_hashes:
                    stats['online_exact_dup'] += 1
                    continue
                    
                # Near Match
                m = get_minhash(text, num_perm=args.num_perm)
                if lsh.query(m):
                    stats['online_near_dup'] += 1
                    continue
                    
                # Accepted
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

    # Generate Report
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
- Online Perplexity Filtered:      {stats['online_perplexity_filtered']:,}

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
