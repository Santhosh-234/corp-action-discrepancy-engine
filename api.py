from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sqlite3
import pandas as pd
import joblib
import uvicorn

app = FastAPI(title="LSEG Corporate Action API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


print("Loading Production XGBoost Model...")
model = joblib.load("production_discrepancy_model.pkl")

def get_db_connection():
    conn = sqlite3.connect("production_audit_trail.db")
    conn.row_factory = sqlite3.Row
    return conn

@app.get("/api/stats")
def get_pipeline_stats():
    """Returns high-level metrics for the dashboard."""
    conn = get_db_connection()
    
    total_docs = conn.execute("SELECT COUNT(*) FROM inferences").fetchone()[0]
    noise_docs = conn.execute("SELECT COUNT(*) FROM inferences WHERE extracted_val = 'None'").fetchone()[0]
    candidate_docs = total_docs - noise_docs
    
    conn.close()
    
    return {
        "total_processed": total_docs,
        "noise_filtered": noise_docs,
        "candidates_extracted": candidate_docs,
        "noise_reduction_rate": f"{(noise_docs / total_docs * 100):.2f}%" if total_docs > 0 else "0%"
    }

@app.get("/api/actions")
def get_recent_actions(limit: int = 50):
    """Fetches recent extractions and runs them through the ML model for risk scoring."""
    conn = get_db_connection()
    
    query = """
        SELECT id, timestamp, vendor, title, extracted_val, confidence, sent_pos, sent_neg, sent_neu
        FROM inferences 
        WHERE extracted_val != 'None' 
        ORDER BY timestamp DESC 
        LIMIT ?
    """
    df = pd.read_sql_query(query, conn, params=(limit,))
    conn.close()
    
    if df.empty:
        return []

    
    X = df[['confidence', 'sent_pos', 'sent_neg', 'sent_neu']]
    
    
    predictions = model.predict(X)
    
    
    df['risk_flag'] = predictions
    df['confidence'] = df['confidence'].round(2)
    
    
    return df.to_dict(orient="records")

if __name__ == "__main__":
    print("--- STARTING API SERVER ON PORT 8000 ---")
    uvicorn.run(app, host="0.0.0.0", port=8000)