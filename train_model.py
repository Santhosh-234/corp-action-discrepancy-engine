import sqlite3
import pandas as pd
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

def train_production_model():
    print("--- 1. EXTRACTING FEATURES FROM PRODUCTION DB ---")
    conn = sqlite3.connect("production_audit_trail.db")
    
    
    query = """
        SELECT confidence, sent_pos, sent_neg, sent_neu 
        FROM inferences 
        WHERE extracted_val != 'None'
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    
    print(f"Loaded {len(df)} corporate action candidates.")

    print("\n--- 2. APPLYING WEAK SUPERVISION LABELING ---")
    
    def label_anomaly(row):
        
        
        if row['sent_neg'] > -1.0 or row['confidence'] < 10.0:
            return 1 
        return 0 
        
    df['label'] = df.apply(label_anomaly, axis=1)
    
    anomaly_count = df['label'].sum()
    print(f"Identified {anomaly_count} high-risk anomalies ({anomaly_count/len(df)*100:.1f}% of actions).")

    print("\n--- 3. TRAINING XGBOOST CLASSIFIER ---")
    X = df[['confidence', 'sent_pos', 'sent_neg', 'sent_neu']]
    y = df['label']

    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        objective='binary:logistic',
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)

    print("\n--- 4. MODEL EVALUATION ---")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred, target_names=["Normal (0)", "Anomaly (1)"]))

    print("\n--- 5. SAVING PRODUCTION MODEL ---")
    joblib.dump(model, "production_discrepancy_model.pkl")
    print("Saved to production_discrepancy_model.pkl")

if __name__ == "__main__":
    train_production_model()