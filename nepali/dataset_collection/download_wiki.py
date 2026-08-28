import os
import urllib.request
import bz2
from tqdm import tqdm
import re

# We will use a simple regex approach since WikiExtractor requires installation and can be finicky.
# For a clean pipeline, a basic XML extraction suffices for plain text.

DUMP_URL = 'https://dumps.wikimedia.org/newiki/latest/newiki-latest-pages-articles.xml.bz2'
DUMP_DIR = '/Users/pranav/LMA/proj/model_l/wikipedia_dump'
DUMP_FILE = os.path.join(DUMP_DIR, 'newiki.xml.bz2')
OUTPUT_FILE = '/Users/pranav/LMA/proj/model_l/raw_data/nepali_wikipedia.txt'

os.makedirs(DUMP_DIR, exist_ok=True)

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

print(f"Downloading Nepali Wikipedia Dump ({DUMP_URL})...")
req = urllib.request.Request(DUMP_URL, headers={'User-Agent': 'Mozilla/5.0'})

with urllib.request.urlopen(req) as response:
    file_size = int(response.headers.get("Content-Length", 0))
    with open(DUMP_FILE, 'wb') as out_file:
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=DUMP_FILE.split('/')[-1], total=file_size) as t:
            while True:
                buffer = response.read(8192)
                if not buffer:
                    break
                out_file.write(buffer)
                t.update(len(buffer))

print("\nExtracting XML and stripping tags to pure text...")

# A very basic Wikipedia XML cleaner. It extracts text within <text> tags and removes wikicode.
# For production pipelines, mwparserfromhell is better, but this gets 90% of the clean text.
doc_count = 0
with bz2.open(DUMP_FILE, 'rt', encoding='utf-8') as f_in, open(OUTPUT_FILE, 'w', encoding='utf-8') as f_out:
    in_text_block = False
    current_text = []
    
    for line in f_in:
        if '<text' in line:
            in_text_block = True
            line = line[line.find('>')+1:]
        
        if in_text_block:
            if '</text>' in line:
                line = line[:line.find('</text>')]
                in_text_block = False
                current_text.append(line)
                
                # We have a full document. Let's clean it.
                full_text = ' '.join(current_text)
                
                # Remove basic wikicode like [[Category:...]], [[File:...]], {{...}}
                full_text = re.sub(r'\{\{.*?\}\}', '', full_text, flags=re.DOTALL)
                full_text = re.sub(r'\[\[(File|Category|Image):.*?\]\]', '', full_text)
                full_text = re.sub(r'\[\[.*?\|(.*?)\]\]', r'\1', full_text) # [[Link|Text]] -> Text
                full_text = re.sub(r'\[\[(.*?)\]\]', r'\1', full_text) # [[Text]] -> Text
                full_text = re.sub(r'<ref.*?</ref>', '', full_text, flags=re.DOTALL)
                full_text = re.sub(r'<.*?>', '', full_text) # Remove remaining HTML tags
                full_text = re.sub(r'==.*?==', '', full_text) # Remove headers
                full_text = full_text.replace("'''", "").replace("''", "")
                
                # Only save if there's substantial text left
                words = full_text.split()
                if len(words) > 20:
                    f_out.write(full_text.strip() + "\n\n")
                    doc_count += 1
                
                current_text = []
            else:
                current_text.append(line)

print(f"Extraction complete! Saved {doc_count} high-quality Wikipedia articles to {OUTPUT_FILE}")
