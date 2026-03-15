import asyncio
import feedparser
import aiosqlite
import time
import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, AutoModelForSequenceClassification

# --- 1. The 10+ Vendor Feeds ---
VENDOR_FEEDS = {
    "Yahoo_Finance": "https://finance.yahoo.com/news/rssindex",
    "PR_Newswire": "https://www.prnewswire.com/rss/financial-services/latest-news/",
    "Business_Wire": "https://feed.businesswire.com/rss/home/?rss=G1lngj&l=en",
    "CNBC_Markets": "https://search.cnbc.com/rs/search/combinedcms/view.xml?profile=120000000&id=10000664",
    "WSJ_Markets": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
    "Investing_com": "https://www.investing.com/rss/news_25.rss",
    "SEC_Edgar": "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&output=atom",
    "GlobeNewswire": "https://www.globenewswire.com/RssFeed/industry/8500-Financial%20Services/feedTitle/GlobeNewswire%20-%20Industry%20News%20on%20Financial%20Services",
    "MarketWatch": "https://feeds.content.dowjones.io/public/rss/mw_topstories",
    "NYT_Business": "https://rss.nytimes.com/services/xml/rss/nyt/Business.xml"
}

# --- 2. GPU Model Initialization ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- BOOTING INFERENCE ENGINE ON {device} ---")

qa_name = "deepset/roberta-base-squad2"
qa_tokenizer = AutoTokenizer.from_pretrained(qa_name)
qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_name, use_safetensors=True).to(device)

sent_name = "ProsusAI/finbert"
sent_tokenizer = AutoTokenizer.from_pretrained(sent_name)
sent_model = AutoModelForSequenceClassification.from_pretrained(sent_name, use_safetensors=True).to(device)

# --- 3. The Inference Logic ---
def run_nlp_pipeline(text):
    """Runs the Hybrid RoBERTa + FinBERT pipeline on a single text."""
    # 1. QA Extraction
    qa_inputs = qa_tokenizer("What is the declared dividend or split?", text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        qa_outputs = qa_model(**qa_inputs)
    
    start_idx = torch.argmax(qa_outputs.start_logits)
    end_idx = torch.argmax(qa_outputs.end_logits)
    confidence = (torch.max(qa_outputs.start_logits) + torch.max(qa_outputs.end_logits)).item()
    answer = qa_tokenizer.decode(qa_inputs.input_ids[0][start_idx : end_idx + 1], skip_special_tokens=True)

    # 2. Sentiment Context (Truncated to save time/memory)
    sent_inputs = sent_tokenizer(text[:512], return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        sent_outputs = sent_model(**sent_inputs)
    logits = sent_outputs.logits.cpu().numpy()[0]

    return {
        "extracted_val": answer if len(answer.strip()) > 0 else "None",
        "confidence": float(confidence),
        "sent_pos": float(logits[0]),
        "sent_neg": float(logits[1]),
        "sent_neu": float(logits[2])
    }

# --- 4. Asynchronous Database Init ---
async def init_db():
    async with aiosqlite.connect("production_audit_trail.db") as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS inferences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                vendor TEXT,
                title TEXT,
                extracted_val TEXT,
                confidence REAL,
                sent_pos REAL,
                sent_neg REAL,
                sent_neu REAL
            )
        """)
        await db.commit()

# --- 5. The Producers (Polling the 10+ Vendors) ---
async def fetch_feed(vendor_name, url, queue, seen_urls):
    while True:
        try:
            # Running synchronous feedparser in an async loop using asyncio.to_thread
            feed = await asyncio.to_thread(feedparser.parse, url)
            for entry in feed.entries[:5]: # Grab latest 5 to avoid overwhelming on startup
                if entry.link not in seen_urls:
                    seen_urls.add(entry.link)
                    # Push to the Message Queue
                    await queue.put({
                        "vendor": vendor_name,
                        "title": entry.title,
                        "summary": entry.get('summary', entry.title)
                    })
        except Exception as e:
            print(f"[{vendor_name}] Feed Error: {e}")
        
        # Sub-minute latency: Check feeds every 45 seconds
        await asyncio.sleep(45)

# --- 6. The Consumer (GPU Processing) ---
async def process_queue(queue):
    async with aiosqlite.connect("production_audit_trail.db") as db:
        while True:
            document = await queue.get()
            
            # Combine title and summary for NLP context
            full_text = f"{document['title']}. {document['summary']}"
            
            # Offload heavy GPU inference to a separate thread so we don't block the async event loop
            nlp_results = await asyncio.to_thread(run_nlp_pipeline, full_text)
            
            # Log to Audit Trail
            await db.execute("""
                INSERT INTO inferences (vendor, title, extracted_val, confidence, sent_pos, sent_neg, sent_neu)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                document['vendor'], 
                document['title'], 
                nlp_results['extracted_val'], 
                nlp_results['confidence'],
                nlp_results['sent_pos'],
                nlp_results['sent_neg'],
                nlp_results['sent_neu']
            ))
            await db.commit()
            
            print(f"[{document['vendor']}] Processed | Value: {nlp_results['extracted_val']} | Conf: {nlp_results['confidence']:.2f}")
            queue.task_done()

# --- Orchestrator ---
async def main():
    await init_db()
    queue = asyncio.Queue()
    seen_urls = set()
    
    print("--- STARTING 10+ VENDOR INGESTION PIPELINE ---")
    
    # Start the GPU Consumer
    consumer_task = asyncio.create_task(process_queue(queue))
    
    # Start the 10 Producer Tasks
    producer_tasks = [
        asyncio.create_task(fetch_feed(vendor, url, queue, seen_urls)) 
        for vendor, url in VENDOR_FEEDS.items()
    ]
    
    await asyncio.gather(consumer_task, *producer_tasks)

if __name__ == "__main__":
    asyncio.run(main())