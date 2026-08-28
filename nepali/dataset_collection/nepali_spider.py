import scrapy
import re

SEED_DOMAINS = [
    "https://www.onlinekhabar.com",
    "https://setopati.com",
    "https://ekantipur.com",
    "https://kathmandupost.com",
    "https://ratopati.com",
    "https://nagariknews.nagariknetwork.com",
    "https://nayapatrikadaily.com",
    "https://nepal1.com",
    "https://np.wikipedia.org",
    "https://ne.wikisource.org",
]

class NepaliSpider(scrapy.Spider):
    name = "nepali_spider"
    start_urls = SEED_DOMAINS
    custom_settings = {
        'FEEDS': {
            '../../data/raw_data/nepali_spider_scraped.jsonl': {
                'format': 'jsonlines',
                'encoding': 'utf8',
                'overwrite': False,
            }
        },
        'DEPTH_LIMIT': 3,
        'DOWNLOAD_DELAY': 1.5,
        'AUTOTHROTTLE_ENABLED': True,
        'USER_AGENT': 'Mozilla/5.0 (compatible; NepaliCorpusBot/1.0)',
        'ROBOTSTXT_OBEY': True,
    }

    NEPALI_UNICODE_RANGE = re.compile(r'[\u0900-\u097F]')

    def parse(self, response):
        # Extract all paragraph text
        paragraphs = response.css('p, article, .content, .article-body').getall()
        for block in paragraphs:
            text = scrapy.Selector(text=block).css('*::text').getall()
            text = ' '.join(t.strip() for t in text if t.strip())

            # Keep only blocks with substantial Nepali script
            nepali_chars = len(self.NEPALI_UNICODE_RANGE.findall(text))
            if nepali_chars < 50:
                continue

            yield {'text': text, 'source': 'manual', 'url': response.url}

        # Follow links within the same domain
        for href in response.css('a::attr(href)').getall():
            full_url = response.urljoin(href)
            if any(domain in full_url for domain in SEED_DOMAINS):
                yield response.follow(href, self.parse)
