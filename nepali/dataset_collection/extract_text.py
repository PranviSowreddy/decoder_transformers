import os
import json

def extract_text_from_jsonl(input_file, output_file):
    print(f"Extracting text from: {input_file}")
    if not os.path.exists(input_file):
        print(f"File not found: {input_file}")
        return

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    doc_count = 0
    with open(input_file, 'r', encoding='utf-8') as f_in, \
         open(output_file, 'w', encoding='utf-8') as f_out:
        for line in f_in:
            if line.strip():
                try:
                    data = json.loads(line)
                    text = data.get('text', '')
                    if text:
                        f_out.write(text.strip() + "\n\n")
                        doc_count += 1
                except json.JSONDecodeError:
                    continue
    
    print(f"Saved {doc_count} documents to: {output_file}\n")

# Define the inputs and outputs
spider1_input = '/Users/pranav/LMA/proj/model_l/1_dataset_collection/nepali_spider_1/nepali_corpus_100k.jsonl'
spider1_output = '/Users/pranav/LMA/proj/model_l/raw_data/nepali_spider_1.txt'

spider2_input_batch2 = '/Users/pranav/LMA/proj/model_l/1_dataset_collection/nepali_spider_2/nepali_spider/nepali_corpus_batch2.jsonl'
spider2_output_batch2 = '/Users/pranav/LMA/proj/model_l/raw_data/nepali_spider_2_batch2.txt'

spider2_input_100k = '/Users/pranav/LMA/proj/model_l/1_dataset_collection/nepali_spider_2/nepali_spider/nepali_corpus_100k.jsonl'
spider2_output_100k = '/Users/pranav/LMA/proj/model_l/raw_data/nepali_spider_2_100k.txt'

spider3_input = '/Users/pranav/LMA/proj/model_l/1_dataset_collection/nepali_spider_3/nepali_spider/nepali_corpus_spider3.jsonl'
spider3_output = '/Users/pranav/LMA/proj/model_l/raw_data/nepali_spider_3.txt'

extract_text_from_jsonl(spider1_input, spider1_output)
extract_text_from_jsonl(spider2_input_batch2, spider2_output_batch2)
extract_text_from_jsonl(spider2_input_100k, spider2_output_100k)
extract_text_from_jsonl(spider3_input, spider3_output)

print("Extraction complete!")
