import random

def create_splits(input_file, train_file, val_file, test_file, val_ratio=0.005, test_ratio=0.005):
    print(f"Reading from {input_file} and splitting...")
    
    with open(input_file, 'r', encoding='utf-8') as fin, \
         open(train_file, 'w', encoding='utf-8') as ftrain, \
         open(val_file, 'w', encoding='utf-8') as fval, \
         open(test_file, 'w', encoding='utf-8') as ftest:
        
        train_cnt = val_cnt = test_cnt = 0
        
        for line in fin:
            r = random.random()
            if r < val_ratio:
                fval.write(line)
                val_cnt += 1
            elif r < val_ratio + test_ratio:
                ftest.write(line)
                test_cnt += 1
            else:
                ftrain.write(line)
                train_cnt += 1
                
    print("\\n================ SPLIT STATISTICS ================")
    print(f"Train Documents:      {train_cnt:,}")
    print(f"Validation Documents: {val_cnt:,}")
    print(f"Test Documents:       {test_cnt:,}")
    print("==================================================")
    print("\\nSplits successfully saved to 1_dataset_collection/telugu_spider/")

if __name__ == '__main__':
    create_splits(
        input_file='1_dataset_collection/telugu_spider/final_corpus.jsonl',
        train_file='1_dataset_collection/telugu_spider/train.jsonl',
        val_file='1_dataset_collection/telugu_spider/val.jsonl',
        test_file='1_dataset_collection/telugu_spider/test.jsonl'
    )
