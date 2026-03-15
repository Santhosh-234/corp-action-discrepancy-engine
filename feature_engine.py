import json
import torch
import pandas as pd
import re
from transformers import AutoTokenizer, AutoModelForQuestionAnswering, AutoModelForSequenceClassification

# Setup Hardware
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executing Engine on: {device}")

# --- Load Models with Security Fix ---
qa_name = "deepset/roberta-base-squad2"
qa_tokenizer = AutoTokenizer.from_pretrained(qa_name)
qa_model = AutoModelForQuestionAnswering.from_pretrained(qa_name, use_safetensors=True).to(device)

sent_name = "ProsusAI/finbert"
sent_tokenizer = AutoTokenizer.from_pretrained(sent_name)
sent_model = AutoModelForSequenceClassification.from_pretrained(sent_name, use_safetensors=True).to(device)

def get_qa_answer(question, context):
    """Bypasses high-level pipelines for raw VRAM control."""
    inputs = qa_tokenizer(question, context, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        outputs = qa_model(**inputs)
    
    start_idx = torch.argmax(outputs.start_logits)
    end_idx = torch.argmax(outputs.end_logits)
    
    # Logic to calculate confidence based on logit spread
    confidence = (torch.max(outputs.start_logits) + torch.max(outputs.end_logits)).item()

    answer_tokens = inputs.input_ids[0][start_idx : end_idx + 1]
    answer = qa_tokenizer.decode(answer_tokens, skip_special_tokens=True)
    return {"answer": answer, "score": confidence}

def get_context_sentiment(text):
    """Extracts the 'vibe' of the sentence around a number."""
    inputs = sent_tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    with torch.no_grad():
        outputs = sent_model(**inputs)
    return outputs.logits.cpu().numpy()[0]

def build_production_feature_matrix():
    with open("real_bulk_sec_data.json", "r", encoding='utf-8') as f:
        documents = json.load(f)
    
    print(f"Analyzing {len(documents)} documents for action candidates...")
    feature_rows = []

    # Keywords we are tracking
    TARGET_ACTIONS = ["dividend", "split", "repurchase"]

    for doc in documents:
        text = doc['text']
        cik = doc['cik']
        
        for action in TARGET_ACTIONS:
            # Find every single mention of the action in the 20k-30k char text
            for match in re.finditer(action, text.lower()):
                start_char = match.start()
                
                # Extract a 300-char window around the keyword for context
                snippet = text[max(0, start_char-150) : min(len(text), start_char+150)]
                
                # Run the NLP Stack
                qa_res = get_qa_answer(f"What is the {action} value?", snippet)
                sent_logits = get_context_sentiment(snippet)
                
                # We only save candidates where RoBERTa actually found a potential number
                if len(qa_res['answer'].strip()) > 0:
                    feature_rows.append({
                        "cik": cik,
                        "action_type": action,
                        "extracted_val": qa_res['answer'],
                        "confidence": qa_res['score'],
                        "doc_position": start_char / len(text),
                        "sent_pos": sent_logits[0],
                        "sent_neg": sent_logits[1],
                        "sent_neu": sent_logits[2]
                    })
        
        # Simple progress tracker
        if len(feature_rows) % 50 == 0:
            print(f"Current candidate count: {len(feature_rows)}")

    df = pd.DataFrame(feature_rows)
    df.to_csv("candidate_features.csv", index=False)
    print(f"\n--- DONE ---")
    print(f"Generated {len(df)} feature vectors from {len(documents)} documents.")

if __name__ == "__main__":
    build_production_feature_matrix()