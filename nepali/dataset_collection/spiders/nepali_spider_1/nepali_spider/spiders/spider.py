import scrapy
from scrapy.spiders import CrawlSpider, Rule
from scrapy.linkextractors import LinkExtractor
import trafilatura
import fasttext
import os

class NepaliBroadSpider(CrawlSpider):
    name = 'nepali_broad'
    
    # allowed_domains removed to allow unrestricted crawling across the entire internet
    # We rely entirely on the FastText model to filter out non-Nepali text!

    # Follow all links that stay within the allowed domains
    rules = (
        Rule(LinkExtractor(), callback='parse_item', follow=True),
    )

    def __init__(self, *args, **kwargs):
        super(NepaliBroadSpider, self).__init__(*args, **kwargs)
        
        # Load the FastText model from the telugu spider directory to reuse it safely
        model_path = '/Users/pranav/LMA/proj/telugu_spider/lid.176.bin'
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"FastText model not found at {model_path}. Please download it.")
            
        self.lang_model = fasttext.load_model(model_path)
        
        # Load seed URLs
        seeds_path = os.path.join(os.path.dirname(__file__), 'seeds.txt')
        with open(seeds_path, 'r') as f:
            self.start_urls = [line.strip() for line in f.readlines() if line.strip()]

    def parse_item(self, response):
        # Skip media files or non-HTML responses
        if not isinstance(response, scrapy.http.HtmlResponse):
            return

        # Extract strictly the main article text
        clean_text = trafilatura.extract(
            response.text, 
            include_links=False, 
            include_images=False,
            include_comments=False
        )
        
        if not clean_text:
            return

        # Drop text that is too short to be useful training data
        if len(clean_text) < 200:
            return

        # Verify the language is actually Nepali
        text_for_lang_id = clean_text.replace('\n', ' ')
        predictions = self.lang_model.predict(text_for_lang_id)
        predicted_lang = predictions[0][0]
        
        if predicted_lang == '__label__ne':
            yield {
                'url': response.url,
                'text': clean_text
            }
