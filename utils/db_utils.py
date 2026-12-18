import sqlite3
import pandas as pd
import os
from datetime import datetime
import json
import joblib


MODEL_DIR = "models"
REGISTRY_PATH = os.path.join("utils",MODEL_DIR, "model_registry.json")
DB_PATH = os.path.join("churn_predictions.db")


#prediction history table

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            gender TEXT,
            SeniorCitizen INTEGER,
            Partner TEXT,
            tenure INTEGER,
            Contract TEXT,
            MonthlyCharges REAL,
            PaymentMethod TEXT,
            prediction TEXT,
            probability REAL,
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """)
init_db()

#Main table
def create_customer_data_table():
    conn = sqlite3.connect("churn_predictions.db")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customer_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            gender TEXT,
            SeniorCitizen INTEGER,
            Partner TEXT,
            tenure INTEGER,
            Contract TEXT,
            MonthlyCharges REAL,
            PaymentMethod TEXT,
            Churn TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.commit()
    conn.close()

create_customer_data_table()


def seed_customer_data_if_empty(csv_path=None):
    """On a fresh deployment the database does not exist yet: load the training CSV once
    so the Data tab and the input-range validation have data to work with."""
    csv_path = csv_path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "customer_data.csv")
    with sqlite3.connect(DB_PATH) as conn:
        if conn.execute("SELECT COUNT(*) FROM customer_data").fetchone()[0] > 0 or not os.path.exists(csv_path):
            return
        df = pd.read_csv(csv_path)
        cols = ["gender", "SeniorCitizen", "Partner", "tenure", "Contract", "MonthlyCharges", "PaymentMethod", "Churn", "timestamp"]
        df[[c for c in cols if c in df.columns]].to_sql("customer_data", conn, if_exists="append", index=False)


seed_customer_data_if_empty()

def insert_prediction(record):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()

        # Insert into prediction_history
        history_columns = ", ".join(record.keys())
        history_placeholders = ", ".join("?" for _ in record)
        history_values = tuple(record.values())
        cursor.execute(f"""
            INSERT INTO prediction_history ({history_columns}) VALUES ({history_placeholders})
        """, history_values)

        # Prepare record for customer_data
        customer_record = record.copy()
        customer_record['Churn'] = customer_record.pop('prediction')
        # Remove 'probability' if not needed in customer_data
        customer_record.pop('probability', None)

        customer_columns = ", ".join(customer_record.keys())
        customer_placeholders = ", ".join("?" for _ in customer_record)
        customer_values = tuple(customer_record.values())
        cursor.execute(f"""
            INSERT INTO customer_data ({customer_columns}) VALUES ({customer_placeholders})
        """, customer_values)

        conn.commit()



def fetch_all_predictions():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql("SELECT * FROM prediction_history ORDER BY id DESC", conn)

#pagination and filtering

# utils/db_utils.py

def fetch_predictions(offset=0, limit=10):
    with sqlite3.connect(DB_PATH) as conn:
        query = """
        SELECT * FROM prediction_history
        ORDER BY id DESC
        LIMIT ? OFFSET ?
        """
        return pd.read_sql(query, conn, params=(limit, offset))

def count_predictions():
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM prediction_history")
        return cursor.fetchone()[0]
    
# utils/db_utils.py

def fetch_filtered_predictions(gender=None, contract=None, prediction=None, offset=0, limit=10):
    with sqlite3.connect(DB_PATH) as conn:
        query = "SELECT * FROM prediction_history WHERE 1=1"
        params = []

        if gender:
            query += " AND gender = ?"
            params.append(gender)
        if contract:
            query += " AND Contract = ?"
            params.append(contract)
        if prediction:
            query += " AND prediction = ?"
            params.append(prediction)

        query += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        return pd.read_sql(query, conn, params=params)

def count_filtered_predictions(gender=None, contract=None, prediction=None):
    with sqlite3.connect(DB_PATH) as conn:
        query = "SELECT COUNT(*) FROM prediction_history WHERE 1=1"
        params = []
        if gender:
            query += " AND gender = ?"; params.append(gender)
        if contract:
            query += " AND Contract = ?"; params.append(contract)
        if prediction:
            query += " AND prediction = ?"; params.append(prediction)
        return conn.execute(query, params).fetchone()[0]

#CRUD operations
'''
def add_record(record):
    with sqlite3.connect(DB_PATH) as conn:
        columns = ", ".join(record.keys())
        placeholders = ", ".join("?" for _ in record)
        values = tuple(record.values())
        conn.execute(f"INSERT INTO customer_data ({columns}) VALUES ({placeholders})", values)

def edit_record(updated_record):
    with sqlite3.connect(DB_PATH) as conn:
        record_id = updated_record.get('id')
        assignments = ", ".join(f"{k} = ?" for k in updated_record.keys())
        values = tuple(updated_record.values()) + (record_id,)
        conn.execute(f"UPDATE customer_data SET {assignments} WHERE id = ?", values)

def delete_record(record_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM customer_data WHERE id = ?", (record_id,))


'''
def fetch_records():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM customer_data", conn)
    

# csv upload

def upload_csv(file):
    import pandas as pd
    import sqlite3
    from datetime import datetime

    # Read the CSV file into a DataFrame
    df = pd.read_csv(file.name)

    # Check if the DataFrame has at least 100 rows
    if df.shape[0] < 100:
        return f"❌ Error: The uploaded CSV has only {df.shape[0]} rows. A minimum of 100 rows is required."

    # Rename 'prediction' column to 'Churn' if present
    if 'prediction' in df.columns:
        df.rename(columns={'prediction': 'Churn'}, inplace=True)

    # Ensure all required columns are present
    required_columns = ['gender', 'SeniorCitizen', 'Partner', 'tenure', 'Contract',
                        'MonthlyCharges', 'PaymentMethod', 'Churn']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        return f"❌ Error: Missing columns in CSV: {', '.join(missing_columns)}"
        

    # Add 'timestamp' column if not present
    if 'timestamp' not in df.columns:
        df['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Connect to the SQLite database
    conn = sqlite3.connect("churn_predictions.db")

    try:
        # Append data to the 'customer_data' table
        df.to_sql('customer_data', conn, if_exists='append', index=False)
        return "✅ CSV data uploaded and appended successfully!"
    except Exception as e:
        return f"❌ Error while uploading CSV: {e}"
    finally:
        conn.close()

#customer_table has no  data so i replace my file

'''def import_csv_to_db(csv_path, db_path='churn_predictions.db'):
    # Read the CSV file
    df = pd.read_csv(csv_path)

    # Connect to the SQLite database
    conn = sqlite3.connect(db_path)

    # Insert data into the 'customer_data' table
    df.to_sql('customer_data', conn, if_exists='replace', index=False)

    conn.close()'''


#min-max range

def get_numeric_ranges():
    conn = sqlite3.connect("churn_predictions.db")
    cursor = conn.cursor()
    cursor.execute("SELECT MIN(tenure), MAX(tenure), MIN(MonthlyCharges), MAX(MonthlyCharges) FROM customer_data")
    min_tenure, max_tenure, min_charges, max_charges = cursor.fetchone()
    conn.close()
    return {
        "tenure": (min_tenure, max_tenure),
        "MonthlyCharges": (min_charges, max_charges)
    }

def load_registry():
    if not os.path.exists(REGISTRY_PATH):
        return {"models": [], "active_model": None}
    with open(REGISTRY_PATH, "r") as f:
        return json.load(f)

def save_registry(registry):
    with open(REGISTRY_PATH, "w") as f:
        json.dump(registry, f, indent=4)

def get_active_model():
    registry = load_registry()
    active_name = registry.get("active_model")
    if not active_name:
        raise Exception("No active model set.")
    for model in registry["models"]:
        if model["name"] == active_name:
            return model
    raise Exception(f"Active model '{active_name}' not found in registry.")

def set_active_model(model_name):
    registry = load_registry()
    if not any(m["name"] == model_name for m in registry["models"]):
        raise Exception(f"Model '{model_name}' not found in registry.")
    registry["active_model"] = model_name
    save_registry(registry)

def list_models():
    registry = load_registry()
    return [m["name"] for m in registry["models"]]

'''available_models = list_models()
print("Available Models:", available_models)


#debugging
if fetch_all_predictions().empty:
    print("DataFrame is empty")
else:
    print("DataFrame has data")

if fetch_all_predictions().shape[0] == 0:
    print("No rows in DataFrame")
else:
    print(f"DataFrame has {fetch_all_predictions().shape[0]} rows")'''

def load_active_model_from_registry():
    registry = load_registry()
    active_name = registry.get("active_model")
    if not active_name:
        raise Exception("No active model set in the registry.")

    for model in registry["models"]:
        if model["name"] == active_name:
            # Join with project root
            relative_path = os.path.normpath(model["path"])  # Fix slashes
            model_path = os.path.join("utils", relative_path) if not relative_path.startswith("utils") else relative_path
            abs_model_path = os.path.abspath(model_path)

            print("Resolved model path:", abs_model_path)

            if not os.path.exists(abs_model_path):
                raise FileNotFoundError(f"Model file '{abs_model_path}' not found.")
            model_obj, features = joblib.load(abs_model_path)
            return model_obj, features

    raise Exception(f"Active model '{active_name}' not found in registry.")


# def get_active_model():
#     registry = load_registry()
#     active_name = registry.get("active_model")
#     if not active_name:
#         raise Exception("No active model set.")
#     for model in registry["models"]:
#         if model["name"] == active_name:
#             return model
#     raise Exception(f"Active model '{active_name}' not found in registry.")