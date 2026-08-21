BOT_NAME = "telugu_spider"
SPIDER_MODULES = ["telugu_spider.spiders"]
NEWSPIDER_MODULE = "telugu_spider.spiders"

# Target 100,000 pages, then safely shut down
CLOSESPIDER_PAGECOUNT = 100000

# Concurrency & Performance
CONCURRENT_REQUESTS = 32
REACTOR_THREADPOOL_MAXSIZE = 16
LOG_LEVEL = 'INFO' # Prevents terminal spam

# Politeness & Anti-Ban
USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
ROBOTSTXT_OBEY = True
COOKIES_ENABLED = False

# AutoThrottle automatically slows down if a target server is struggling
AUTOTHROTTLE_ENABLED = True
AUTOTHROTTLE_START_DELAY = 1.0
AUTOTHROTTLE_MAX_DELAY = 10.0
AUTOTHROTTLE_TARGET_CONCURRENCY = 2.0

# Memory Management
DEPTH_LIMIT = 5 # Prevents infinite loops in calendars or pagination
DEPTH_PRIORITY = 1
SCHEDULER_DISK_QUEUE = 'scrapy.squeues.PickleFifoDiskQueue'
SCHEDULER_MEMORY_QUEUE = 'scrapy.squeues.FifoMemoryQueue'

# Output formatting
FEEDS = {
    'telugu_corpus_100k.jsonl': {
        'format': 'jsonlines',
        'encoding': 'utf8',
        'store_empty': False,
    },
}

REQUEST_FINGERPRINTER_IMPLEMENTATION = "2.7"
TWISTED_REACTOR = "twisted.internet.asyncioreactor.AsyncioSelectorReactor"
FEED_EXPORT_ENCODING = "utf-8"