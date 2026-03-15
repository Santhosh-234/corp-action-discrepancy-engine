import sqlite3
import pandas as pd

def verify_production_db():
    print("--- CONNECTING TO PRODUCTION AUDIT TRAIL ---")
    conn = sqlite3.connect("production_audit_trail.db")
    
    
    total_rows = pd.read_sql_query("SELECT COUNT(*) as total FROM inferences", conn).iloc[0]['total']
    print(f"\nTotal Documents Processed: {total_rows:,}")
    
    if total_rows == 0:
        print("Database is empty. Backfill did not complete successfully.")
        return

    
    noise_rows = pd.read_sql_query("SELECT COUNT(*) as noise FROM inferences WHERE extracted_val = 'None'", conn).iloc[0]['noise']
    noise_ratio = (noise_rows / total_rows) * 100
    print(f"Noise Filtered (No Action Found): {noise_rows:,} ({noise_ratio:.2f}%)")
    
    
    action_rows = total_rows - noise_rows
    print(f"Corporate Action Candidates Extracted: {action_rows:,}")
    
    
    if action_rows > 0:
        print("\n--- RECENT HIGH-CONFIDENCE EXTRACTIONS ---")
        query = """
            SELECT timestamp, vendor, extracted_val, confidence, sent_pos, sent_neg 
            FROM inferences 
            WHERE extracted_val != 'None' 
            ORDER BY confidence DESC 
            LIMIT 10
        """
        df = pd.read_sql_query(query, conn)
        
        df['confidence'] = df['confidence'].round(2)
        df['sent_pos'] = df['sent_pos'].round(2)
        df['sent_neg'] = df['sent_neg'].round(2)
        print(df.to_string(index=False))

    conn.close()

if __name__ == "__main__":
    verify_production_db()