import os
import sys
import argparse
import re
import hashlib
import fasttext
import string
import kenlm
from tqdm import tqdm
from datasketch import MinHash, MinHashLSH
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def is_telugu(text, model, threshold=0.5):
    """Filter out non-Telugu text using FastText lid.176.bin"""
    text = text.replace('\n', ' ')
    predictions = model.predict(text, k=1)
    if predictions[0][0] == '__label__te' and predictions[1][0] >= threshold:
        return True
    return False

def check_heuristics(text):
    """Heuristic filters based on rules/metrics"""
    words = text.split()
    
    # Length thresholds
    if len(words) < 5:
        return False, "too_short"
    if len(text) > 100000:
        return False, "too_long"
        
    # Symbol ratio (count explicit punctuation to avoid falsely flagging Telugu vowel marks)
    import string
    punctuation = set(string.punctuation)
    symbol_count = sum(1 for c in text if c in punctuation)
    if symbol_count / max(1, len(text)) > 0.15: # if more than 15% of characters are punctuation
        return False, "high_symbol_ratio"
        
    # Repetition: if highly repetitive
    unique_words = set(words)
    if len(words) > 20 and len(unique_words) / len(words) < 0.2:
        return False, "highly_repetitive"
        
    return True, ""

def get_minhash(text, num_perm=64):
    """Compute MinHash for near-duplicate detection"""
    m = MinHash(num_perm=num_perm)
    for word in text.split():
        m.update(word.encode('utf8'))
    return m

def main():
    parser = argparse.ArgumentParser(description="Data Processing and Cleaning Pipeline")
    parser.add_argument("--input", required=True, help="Input corpus file (.txt or .jsonl)")
    parser.add_argument("--output", required=True, help="Output cleaned file")
    parser.add_argument("--fasttext_model", required=True, help="Path to lid.176.bin")
    parser.add_argument("--kenlm_model", required=False, default=None, help="Path to KenLM model (optional)")
    parser.add_argument("--perplexity_threshold", type=float, default=30000.0, help="Perplexity cutoff")
    parser.add_argument("--jaccard_threshold", type=float, default=0.8, help="Jaccard similarity threshold for LSH")
    parser.add_argument("--num_perm", type=int, default=64, help="MinHash permutations (memory/accuracy tradeoff)")
    args = parser.parse_args()

    logging.info("Loading FastText Model for Language Filtering...")
    try:
        # Suppress fasttext warnings
        fasttext.FastText.eprint = lambda x: None
        ft_model = fasttext.load_model(args.fasttext_model)
    except Exception as e:
        logging.error(f"Failed to load fasttext model: {e}")
        sys.exit(1)
        
    lm_model = None
    if args.kenlm_model:
        logging.info("Loading KenLM Model for Perplexity Filtering...")
        try:
            lm_model = kenlm.Model(args.kenlm_model)
        except Exception as e:
            logging.warning(f"Failed to load KenLM model (is it a SentencePiece model instead?). Skipping perplexity filtering. Error: {e}")
        
    logging.info("Initializing Deduplication Data Structures (MinHash LSH & Exact Match)...")
    exact_hashes = set()
    lsh = MinHashLSH(threshold=args.jaccard_threshold, num_perm=args.num_perm)
    
    file_size = os.path.getsize(args.input)
    stats = {
        'total': 0, 'kept': 0, 'lang_filtered': 0, 
        'heuristic_filtered': 0, 'perplexity_filtered': 0, 
        'exact_dup': 0, 'near_dup': 0, 'total_tokens': 0
    }
    
    logging.info(f"Starting processing on {args.input}")
    try:
        with open(args.input, 'r', encoding='utf-8', errors='ignore') as fin, \
             open(args.output, 'w', encoding='utf-8') as fout, \
             tqdm(total=file_size, unit='B', unit_scale=True, desc="Processing pipeline") as pbar:
             
            for i, line in enumerate(fin):
                line_size = len(line.encode('utf-8'))
                pbar.update(line_size)
                
                text = line.strip()
                if not text:
                    continue
                
                stats['total'] += 1
                
                # 1. Language Filtering
                if not is_telugu(text, ft_model):
                    stats['lang_filtered'] += 1
                    continue
                    
                # 1.5 Strip English Characters, Numericals and Punctuation
                text = re.sub(r'[a-zA-Z0-9]', '', text)
                text = text.translate(str.maketrans('', '', string.punctuation))
                text = re.sub(r'\s+', ' ', text).strip()
                if not text:
                    continue
                    
                # 2. Heuristics & Rules
                passed, reason = check_heuristics(text)
                if not passed:
                    stats['heuristic_filtered'] += 1
                    continue
                    
                # 3. Perplexity Scorer
                if lm_model is not None:
                    words = text.split()
                    if len(words) == 0:
                        continue
                    
                    log_prob = lm_model.score(text)
                    cross_entropy = -log_prob / len(words)
                    try:
                        perplexity = 10 ** cross_entropy
                    except OverflowError:
                        perplexity = float('inf')
                        
                    if perplexity > args.perplexity_threshold:
                        stats['perplexity_filtered'] += 1
                        continue
                    
                # 4. Exact Match Deduplication
                h = hashlib.md5(text.encode('utf-8')).hexdigest()
                if h in exact_hashes:
                    stats['exact_dup'] += 1
                    continue
                
                # 5. Near Deduplication (MinHash + LSH)
                m = get_minhash(text, num_perm=args.num_perm)
                result = lsh.query(m)
                if result:
                    stats['near_dup'] += 1
                    continue
                    
                # Passed all filters! Store state and write.
                exact_hashes.add(h)
                lsh.insert(str(i), m)
                fout.write(text + '\n') # write the cleaned text
                stats['kept'] += 1
                stats['total_tokens'] += len(text.split())
                
    except KeyboardInterrupt:
        logging.warning("\nProcessing interrupted by user. Generating partial report...")
        
    logging.info("\n================ REPORT ================")
    logging.info(f"Total documents processed: {stats['total']}")
    logging.info(f"Documents kept:            {stats['kept']} ({stats['kept']/max(1, stats['total'])*100:.2f}%)")
    logging.info(f"Total tokens (words) kept: {stats['total_tokens']}")
    logging.info(f"Filtered - Language:       {stats['lang_filtered']}")
    logging.info(f"Filtered - Heuristics:     {stats['heuristic_filtered']}")
    logging.info(f"Filtered - Perplexity:     {stats['perplexity_filtered']}")
    logging.info(f"Filtered - Exact Dup:      {stats['exact_dup']}")
    logging.info(f"Filtered - Near Dup:       {stats['near_dup']}")
    logging.info("========================================")
    logging.info(f"Cleaned output saved to: {args.output}")

if __name__ == '__main__':
    main()
