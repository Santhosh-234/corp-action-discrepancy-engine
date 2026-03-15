import sqlite3
import time
import torch
import re
from datetime import datetime
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, AutoModelForSequenceClassification

# --- 1. GPU Initialization ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- BOOTING REAL-WORLD INFERENCE ENGINE ON {device} ---")

qa_name = "deepset/roberta-base-squad2"
qa_tokenizer = AutoTokenizer.from_pretrained(qa_name)
# FORCING SAFETENSORS TO BYPASS PYTORCH VULNERABILITY
qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_name, use_safetensors=True).to(device)

sent_name = "ProsusAI/finbert"
sent_tokenizer = AutoTokenizer.from_pretrained(sent_name)
# FORCING SAFETENSORS TO BYPASS PYTORCH VULNERABILITY
sent_model = AutoModelForSequenceClassification.from_pretrained(sent_name, use_safetensors=True).to(device)

TARGET_ACTIONS = ["dividend", "stock split", "repurchase"]

# --- 2. Database Initialization ---
def init_db():
    conn = sqlite3.connect("production_audit_trail.db")
    cursor = conn.cursor()
    cursor.execute("""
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
    # Crucial for dashboard performance at 500k+ rows
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_timestamp ON inferences(timestamp)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_vendor ON inferences(vendor)")
    conn.commit()
    return conn, cursor

# --- 3. The NLP Pipeline ---
def run_gpu_extraction(text, action):
    # RoBERTa
    qa_inputs = qa_tokenizer(f"What is the {action} value?", text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        qa_outputs = qa_model(**qa_inputs)
    
    start_idx = torch.argmax(qa_outputs.start_logits)
    end_idx = torch.argmax(qa_outputs.end_logits)
    confidence = (torch.max(qa_outputs.start_logits) + torch.max(qa_outputs.end_logits)).item()
    answer = qa_tokenizer.decode(qa_inputs.input_ids[0][start_idx : end_idx + 1], skip_special_tokens=True)

    # FinBERT
    sent_inputs = sent_tokenizer(text[:512], return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        sent_outputs = sent_model(**sent_inputs)
    logits = sent_outputs.logits.cpu().numpy()[0]

    return answer if len(answer.strip()) > 0 else "None", float(confidence), float(logits[0]), float(logits[1]), float(logits[2])

# --- 4. The Massive Streaming Loop ---
def run_massive_backfill(target_count=500000):
    conn, cursor = init_db()
    
    # Swapped to the open, ungated cc_news dataset (708,000+ real news articles)
    print("Connecting to Open News Stream (708K+ records)...")
    dataset = load_dataset("cc_news", split="train", streaming=True)
    
    processed_count = 0
    batch_records = []
    start_time = time.time()
    
    for row in dataset:
        if processed_count >= target_count:
            break
            
        # cc_news maps directly to our schema concepts
        text = str(row.get('text', ''))
        title = str(row.get('title', 'Unknown Title'))[:200]  # Cap title length
        vendor = str(row.get('domain', 'cc_news_stream'))
        timestamp = str(row.get('date', datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        
        # Fast-Path Heuristic: Only wake up the GPU if the text mentions an action
        action_found = False
        for action in TARGET_ACTIONS:
            if action in text.lower():
                action_found = True
                
                # Extract a smaller window around the keyword for the GPU
                match_idx = text.lower().find(action)
                snippet = text[max(0, match_idx-150) : min(len(text), match_idx+150)]
                
                val, conf, pos, neg, neu = run_gpu_extraction(snippet, action)
                
                batch_records.append((timestamp, vendor, title, val, conf, pos, neg, neu))
                break # Move to next document once we find an action
        
        # If no action was found, log it as noise (saving massive GPU time)
        if not action_found:
            batch_records.append((timestamp, vendor, title, "None", 0.0, 0.0, 0.0, 0.0))

        processed_count += 1
        
        # Batch Insert into SQLite for extreme performance
        if len(batch_records) >= 5000:
            cursor.executemany("""
                INSERT INTO inferences (timestamp, vendor, title, extracted_val, confidence, sent_pos, sent_neg, sent_neu)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, batch_records)
            conn.commit()
            batch_records = []
            
            elapsed = time.time() - start_time
            rate = processed_count / elapsed
            print(f"Processed: {processed_count:,} / {target_count:,} | Speed: {rate:.0f} docs/sec")

    # Clean up the final batch
    if batch_records:
        cursor.executemany("""
            INSERT INTO inferences (timestamp, vendor, title, extracted_val, confidence, sent_pos, sent_neg, sent_neu) 
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, batch_records)
        conn.commit()
        
    conn.close()
    print(f"\n--- BACKFILL COMPLETE ---")
    print(f"Successfully processed {processed_count:,} real documents.")

if __name__ == "__main__":
    run_massive_backfill()