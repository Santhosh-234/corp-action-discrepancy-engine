import sqlite3
import pandas as pd

def check_audit_trail():
    conn = sqlite3.connect("audit_trail.db")
    
    # Query the database for records where the GPU actually did work
    query = """
        SELECT timestamp, ticker, action_type, extracted_value, confidence 
        FROM compliance_logs 
        WHERE action_type != 'Unknown / Earnings'
        ORDER BY id DESC LIMIT 10
    """
    
    df = pd.read_sql_query(query, conn)
    print("\n--- LAST 10 GPU INFERENCES FROM AUDIT TRAIL ---")
    print(df.to_string(index=False))
    
    conn.close()

if __name__ == "__main__":
    check_audit_trail()