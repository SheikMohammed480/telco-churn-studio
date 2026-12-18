import gradio as gr
import pandas as pd
import joblib
import os
from utils.db_utils import init_db, insert_prediction, fetch_all_predictions,fetch_predictions,fetch_filtered_predictions,count_filtered_predictions,upload_csv,fetch_records,get_numeric_ranges,load_registry,set_active_model,save_registry, get_active_model
from datetime import datetime
import sqlite3
from utils.train_model import train_and_save_model, load_active_model
from utils.preprocess_utils import DEFAULT_CSV_PATH, prepare_inference_dataframe
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report
import json
from utils.visuals_utils import model_summary
import base64

CSV_PATH = DEFAULT_CSV_PATH
MODEL_DIR = "models"
MODEL_REGISTRY = os.path.join("utils", "models", "model_registry.json")

#replacing the table
#import_csv_to_db(CSV_PATH,'churn_predictions.db')



#validate inputs

def validate_inputs(tenure, charges):
    ranges = get_numeric_ranges()
    if not (ranges["tenure"][0] <= tenure <= ranges["tenure"][1]):
        return False, f"Tenure must be between {ranges['tenure'][0]} and {ranges['tenure'][1]}"
    if not (ranges["MonthlyCharges"][0] <= charges <= ranges["MonthlyCharges"][1]):
        return False, f"Monthly Charges must be between {ranges['MonthlyCharges'][0]} and {ranges['MonthlyCharges'][1]}"
    return True, ""

def get_active_model_path():
    if not os.path.exists(MODEL_REGISTRY):
        raise FileNotFoundError("Model registry not found.")

    with open(MODEL_REGISTRY, "r") as f:
        registry = json.load(f)

    active_model_name = registry.get("active_model")
    if not active_model_name:
        raise ValueError("No active model is set in the registry.")

    model_path = os.path.join("utils",MODEL_DIR, active_model_name)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Active model file '{model_path}' does not exist.")

    return model_path


# def load_active_model():
#     model_path = get_active_model_path()
#     model = joblib.load(model_path)
#     # Assuming the feature columns are stored in a separate file
#     feature_cols_path = model_path.replace('.pkl', '_features.json')
#     with open(feature_cols_path, 'r') as f:
#         feature_cols = json.load(f)
#     return model, feature_cols





# Load model and feature columns

def _notice(msg, kind="warn"):
    return f'<div class="notice {kind}">{msg}</div>'


def predict_churn(gender, senior, partner, tenure, contract, charges, payment):
    if not all([gender, partner, contract, payment]) or tenure is None or charges is None:
        return _notice("Please fill in every field before predicting.")
    is_valid, message = validate_inputs(tenure, charges)
    if not is_valid:
        return _notice(message)

    input_data = {
        "gender": gender,
        "SeniorCitizen": int(bool(senior)),
        "Partner": partner,
        "tenure": int(tenure),
        "Contract": contract,
        "MonthlyCharges": float(charges),
        "PaymentMethod": payment,
    }
    model, feature_cols = load_active_model()  # always use the currently active model
    df_input = prepare_inference_dataframe(input_data, feature_cols)
    prediction = model.predict(df_input)[0]
    proba = float(model.predict_proba(df_input)[0][1])
    result = "Yes" if prediction == 1 else "No"

    insert_prediction({**input_data, "prediction": result, "probability": proba,
                       "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")})

    tier, css = ("High risk", "high") if proba >= 0.70 else ("Medium risk", "med") if proba >= 0.40 else ("Low risk", "low")
    headline = "Likely to churn" if result == "Yes" else "Likely to stay"
    pct = round(proba * 100, 1)
    return f"""
    <div class="result {css}">
      <div class="result-top">
        <div><div class="eyebrow">Prediction</div><div class="headline">{headline}</div></div>
        <span class="pill {css}">{tier}</span>
      </div>
      <div class="gauge"><div class="gauge-fill" style="width:{pct}%"></div></div>
      <div class="gauge-labels"><span>0%</span><span class="pct">{pct}% churn probability</span><span>100%</span></div>
      <div class="facts">
        <span>{gender}</span><span>{"Senior" if senior else "Non-senior"}</span><span>Partner: {partner}</span>
        <span>{int(tenure)} months</span><span>{contract}</span><span>₹{float(charges):,.2f}/mo</span><span>{payment}</span>
      </div>
    </div>"""


def dashboard_stats():
    try:
        with sqlite3.connect("churn_predictions.db") as conn:
            total, churn = conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(prediction='Yes'),0) FROM prediction_history").fetchone()
            customers = conn.execute("SELECT COUNT(*) FROM customer_data").fetchone()[0]
    except Exception:
        total = churn = customers = 0
    try:
        active = load_registry().get("active_model") or "none"
    except Exception:
        active = "none"
    rate = f"{(churn / total * 100):.0f}%" if total else "–"
    def card(label, value, cls=""):
        return f'<div class="kpi {cls}"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div></div>'
    return ('<div class="kpis">' + card("Predictions made", f"{total:,}") + card("Flagged as churn", rate, "warn")
            + card("Customers in database", f"{customers:,}") + card("Active model", f'<span class="small">{active}</span>') + '</div>')


page_size = 10


def update_filtered_history(gender, contract, prediction, page_num):
    page_num = max(1, int(page_num or 1))
    offset = (page_num - 1) * page_size
    df = fetch_filtered_predictions(gender, contract, prediction, offset=offset, limit=page_size)
    total = count_filtered_predictions(gender, contract, prediction)
    pages = max(1, -(-total // page_size))
    return df, page_num, f"Page {page_num} of {pages} ({total} records)"


def history_apply(gender, contract, prediction):
    return update_filtered_history(gender, contract, prediction, 1)


def history_step(gender, contract, prediction, page_num, step):
    total = count_filtered_predictions(gender, contract, prediction)
    pages = max(1, -(-total // page_size))
    new_page = min(max(1, int(page_num or 1) + step), pages)
    return update_filtered_history(gender, contract, prediction, new_page)


#to display for edit
def fetch_data():
    conn = sqlite3.connect("churn_predictions.db")
    df = pd.read_sql_query("SELECT * FROM customer_data", conn)
    conn.close()
    return df






#add row

def add_customer(gender, senior_citizen, partner, tenure, contract, monthly_charges, payment_method, prediction):
    try:
        conn = sqlite3.connect("churn_predictions.db")
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO customer_data (
                gender,
                SeniorCitizen,
                Partner,
                tenure,
                Contract,
                MonthlyCharges,
                PaymentMethod,
                Churn
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (gender, senior_citizen, partner, tenure, contract, monthly_charges, payment_method,prediction))
        conn.commit()
        conn.close()
        return "✅ New customer added successfully!"
    except Exception as e:
        return f"❌ Error: {e}"
#edit row    
def update_record(updated_df):
    conn = sqlite3.connect("churn_predictions.db")
    cursor = conn.cursor()
    for index, row in updated_df.iterrows():
        cursor.execute("""
            UPDATE customer_data SET
                gender = ?,
                SeniorCitizen = ?,
                Partner = ?,
                tenure = ?,
                Contract = ?,
                MonthlyCharges = ?,
                PaymentMethod = ?,
                Churn = ?
            WHERE id = ?
        """, (
            row["gender"],
            row["SeniorCitizen"],
            row["Partner"],
            row["tenure"],
            row["Contract"],
            row["MonthlyCharges"],
            row["PaymentMethod"],
            row["Churn"],
            row["id"]
        ))
    conn.commit()
    conn.close()
    return "✅ Records updated successfully!"

#delete rows
# def delete_records(selected_df):
#     selected_indices = selected_df['id'].tolist()
#     conn = sqlite3.connect("churn_predictions.db")
#     cursor = conn.cursor()
#     cursor.executemany("DELETE FROM customer_data WHERE id = ?", [(idx,) for idx in selected_indices])
#     conn.commit()
#     conn.close()
#     return f"🗑️ Deleted {len(selected_indices)} records successfully!"

def delete_single_row(row_df):
    if row_df is not None and isinstance(row_df, pd.DataFrame):
        try:
            row_id = int(row_df.iloc[0]["id"])  # Extract ID from the first row
            conn = sqlite3.connect("churn_predictions.db")
            cursor = conn.cursor()
            cursor.execute("DELETE FROM customer_data WHERE id = ?", (row_id,))
            conn.commit()
            conn.close()
            return f"🗑️ Deleted record with ID {row_id}"
        except Exception as e:
            return f"❌ Error deleting row: {e}"
    return "⚠️ No row selected or invalid format."













ranges = get_numeric_ranges()

def train_model_interface(train_ratio, use_smote):
    try:
        result = train_and_save_model(train_ratio=train_ratio, use_smote=use_smote)
        if not result:
            return "❌ Training failed - no model was returned"
        model_name, report = result
        return f"✅ Model '{model_name}' trained successfully.\n\n📊 Performance Report:\n{report}"
    except Exception as e:
        return f"❌ An error occurred during training: {str(e)}"
    
def list_models():
    registry = load_registry()
    models = registry.get("models", [])
    if not models:
        return pd.DataFrame(columns=["Name", "Accuracy", "Trained At"])
    return pd.DataFrame(models)

def activate_model_ui(model_name):
    return set_active_model(model_name)

#train button 
def train_model_from_db():
    """Use the same pipeline as the Train Model panel so features stay consistent."""
    return train_model_interface(0.8, True)


def refresh_models_ui():
    try:
        registry = load_registry()
        if not registry:
            return [], "No active model"
        
        models = registry.get("models", [])
        active_model = registry.get("active_model", None)
        
        # Get just the model names for the dropdown
        model_names = [m["name"] for m in models]
        
        # Get the active model name (or None if not set)
        active_name = active_model if active_model in model_names else None
        
        return model_names, active_name or "No active model set."
    except Exception as e:
        print(f"Error loading registry: {e}")
        return [], "Error loading models"

# ---------------------------------------------------------------- UI
CSS = """
:root { --brand:#4f46e5; --brand2:#7c3aed; --ink:var(--body-text-color); --muted:var(--body-text-color-subdued); --line:var(--border-color-primary); }
.gradio-container { max-width: 1180px !important; margin: auto; font-family: 'Inter', system-ui, sans-serif; }
.hero { background: linear-gradient(120deg,#4f46e5 0%,#7c3aed 55%,#db2777 100%); color:#fff; border-radius:20px;
        padding:28px 32px; margin-bottom:14px; box-shadow:0 10px 30px -12px rgba(79,70,229,.6); }
.hero h1 { margin:0; font-size:28px; font-weight:800; letter-spacing:-.5px; }
.hero p { margin:6px 0 0; opacity:.9; font-size:15px; }
.kpis { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:10px; }
.kpi { background:var(--block-background-fill); border:1px solid var(--border-color-primary); border-radius:14px; padding:14px 16px; }
.kpi-label { font-size:12px; text-transform:uppercase; letter-spacing:.06em; color:var(--body-text-color-subdued); font-weight:600; }
.kpi-value { font-size:26px; font-weight:800; margin-top:4px; color:var(--body-text-color); }
.kpi.warn .kpi-value { color:#dc2626; }
.kpi-value .small { font-size:12px; font-weight:600; word-break:break-all; line-height:1.3; display:block; padding-top:6px; }
.card { background:var(--block-background-fill); border:1px solid var(--border-color-primary); border-radius:16px; padding:18px !important; }
.section-title { font-weight:700; font-size:16px; margin-bottom:4px; }
.hint { color:var(--body-text-color-subdued); font-size:13px; }
.primary-btn { background:linear-gradient(120deg,#4f46e5,#7c3aed) !important; color:#fff !important; border:none !important;
               font-weight:700 !important; border-radius:12px !important; box-shadow:0 6px 16px -6px rgba(79,70,229,.7); }
.danger-btn { background:#fee2e2 !important; color:#b91c1c !important; border:1px solid #fecaca !important; border-radius:12px !important; font-weight:600 !important; }
.tab-nav button, button[role=tab] { font-weight:600 !important; }
.result { border-radius:16px; padding:20px; border:1px solid var(--border-color-primary); }
.result.high { background:#fef2f2; border-color:#fecaca; } .result.med { background:#fffbeb; border-color:#fde68a; } .result.low { background:#f0fdf4; border-color:#bbf7d0; }
.result-top { display:flex; justify-content:space-between; align-items:center; }
.eyebrow { font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:#64748b; font-weight:700; }
.headline { font-size:26px; font-weight:800; color:#0f172a; }
.pill { padding:6px 14px; border-radius:999px; font-weight:700; font-size:13px; color:#fff; }
.pill.high { background:#dc2626; } .pill.med { background:#d97706; } .pill.low { background:#16a34a; }
.gauge { height:14px; background:#e2e8f0; border-radius:999px; margin:18px 0 6px; overflow:hidden; }
.gauge-fill { height:100%; border-radius:999px; background:linear-gradient(90deg,#16a34a,#f59e0b,#dc2626); background-size:400px 100%; }
.gauge-labels { display:flex; justify-content:space-between; font-size:12px; color:#64748b; } .gauge-labels .pct { font-weight:800; color:#0f172a; font-size:14px; }
.facts { display:flex; flex-wrap:wrap; gap:6px; margin-top:14px; }
.facts span { background:#fff; border:1px solid #e2e8f0; border-radius:999px; padding:4px 11px; font-size:12px; color:#334155; }
.notice { padding:14px 16px; border-radius:12px; font-weight:600; } .notice.warn { background:#fffbeb; color:#92400e; border:1px solid #fde68a; }
.empty { text-align:center; color:#94a3b8; padding:44px 10px; border:2px dashed #e2e8f0; border-radius:16px; }
@media (max-width:760px){ .kpis{grid-template-columns:repeat(2,1fr);} }
"""

THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
                       radius_size=gr.themes.sizes.radius_lg, font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

GENDERS = ["Male", "Female"]
CONTRACTS = ["Month-to-month", "One year", "Two year"]
PAYMENTS = ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
EMPTY_RESULT = '<div class="empty">Fill in the customer details and press <b>Predict churn</b> to see the result.</div>'

with gr.Blocks(title="Telco Churn Studio") as demo:
    gr.HTML('<div class="hero"><h1>📡 Telco Churn Studio</h1>'
            '<p>Predict which telecom customers are about to leave, manage your data and retrain models — all in one place.</p></div>')
    kpi_html = gr.HTML(dashboard_stats)

    with gr.Tabs():
        # ---------------------------------------------------------- Predict
        with gr.Tab("🔮 Predict"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5, elem_classes="card"):
                    gr.HTML('<div class="section-title">Customer details</div><div class="hint">Tenure and charges are checked against ranges seen in your data.</div>')
                    with gr.Row():
                        gender = gr.Dropdown(GENDERS, label="Gender")
                        partner = gr.Dropdown(["Yes", "No"], label="Partner")
                        senior = gr.Checkbox(label="Senior citizen")
                    with gr.Row():
                        tenure = gr.Number(label=f"Tenure in months ({ranges['tenure'][0]}–{ranges['tenure'][1]})", minimum=ranges["tenure"][0],
                                           maximum=ranges["tenure"][1], step=1, precision=0)
                        charges = gr.Number(label=f"Monthly charges ({ranges['MonthlyCharges'][0]}–{ranges['MonthlyCharges'][1]})",
                                            minimum=ranges["MonthlyCharges"][0], maximum=ranges["MonthlyCharges"][1], step=0.01, precision=2)
                    contract = gr.Dropdown(CONTRACTS, label="Contract type")
                    payment = gr.Dropdown(PAYMENTS, label="Payment method")
                    predict_btn = gr.Button("🚀 Predict churn", elem_classes="primary-btn", size="lg")
                with gr.Column(scale=4, elem_classes="card"):
                    gr.HTML('<div class="section-title">Result</div>')
                    output = gr.HTML(EMPTY_RESULT)
                    gr.Examples(
                        examples=[["Female", False, "No", 3, "Month-to-month", 85.5, "Electronic check"],
                                  ["Male", False, "Yes", 60, "Two year", 55.0, "Credit card (automatic)"]],
                        inputs=[gender, senior, partner, tenure, contract, charges, payment], label="Try an example")
            predict_btn.click(predict_churn, [gender, senior, partner, tenure, contract, charges, payment], output).then(dashboard_stats, None, kpi_html)

        # ---------------------------------------------------------- History
        with gr.Tab("📜 History") as history_tab:
            with gr.Column(elem_classes="card"):
                with gr.Row():
                    gender_filter = gr.Dropdown(["", "Male", "Female"], label="Gender", value="")
                    contract_filter = gr.Dropdown([""] + CONTRACTS, label="Contract", value="")
                    prediction_filter = gr.Dropdown(["", "Yes", "No"], label="Prediction", value="")
                    page_input = gr.Number(value=1, label="Page", precision=0, minimum=1)
                history_output = gr.Dataframe(interactive=False, wrap=True)
                with gr.Row():
                    prev_btn = gr.Button("⬅ Previous")
                    page_info = gr.Markdown("Page 1")
                    next_btn = gr.Button("Next ➡")
                    filter_btn = gr.Button("Apply filters", elem_classes="primary-btn")
            hist_inputs = [gender_filter, contract_filter, prediction_filter]
            hist_outputs = [history_output, page_input, page_info]
            filter_btn.click(history_apply, hist_inputs, hist_outputs)
            prev_btn.click(lambda g, c, p, n: history_step(g, c, p, n, -1), hist_inputs + [page_input], hist_outputs)
            next_btn.click(lambda g, c, p, n: history_step(g, c, p, n, 1), hist_inputs + [page_input], hist_outputs)
            page_input.submit(update_filtered_history, hist_inputs + [page_input], hist_outputs)
            history_tab.select(history_apply, hist_inputs, hist_outputs)

        # ---------------------------------------------------------- Data
        with gr.Tab("🗂️ Data"):
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes="card"):
                    gr.HTML('<div class="section-title">Upload CSV</div><div class="hint">At least 100 records. Refresh the table below afterwards.</div>')
                    file_input = gr.File(label="Drop a CSV here", file_types=[".csv"])
                    output_text = gr.Textbox(label="Validation result", lines=2, interactive=False)
                    file_input.change(upload_csv, file_input, output_text)
                with gr.Column(elem_classes="card"):
                    gr.HTML('<div class="section-title">Add a customer</div>')
                    with gr.Row():
                        a_gender = gr.Dropdown(GENDERS, label="Gender")
                        a_senior = gr.Dropdown([0, 1], label="Senior (0/1)")
                        a_partner = gr.Dropdown(["Yes", "No"], label="Partner")
                    with gr.Row():
                        a_tenure = gr.Number(label="Tenure (months)")
                        a_charges = gr.Number(label="Monthly charges")
                        a_churn = gr.Dropdown(["Yes", "No"], label="Churn")
                    with gr.Row():
                        a_contract = gr.Dropdown(CONTRACTS, label="Contract")
                        a_payment = gr.Dropdown(PAYMENTS, label="Payment method")
                    add_btn = gr.Button("➕ Add customer", elem_classes="primary-btn")
                    add_status = gr.Textbox(label="Status", interactive=False)
                    add_btn.click(add_customer, [a_gender, a_senior, a_partner, a_tenure, a_contract, a_charges, a_payment, a_churn], add_status)
            with gr.Column(elem_classes="card"):
                gr.HTML('<div class="section-title">Customer records</div><div class="hint">Edit cells and press Save, or click a row and delete it.</div>')
                data_table = gr.Dataframe(value=fetch_data, interactive=True, wrap=True)
                with gr.Row():
                    refresh_data_btn = gr.Button("🔄 Reload")
                    update_button = gr.Button("💾 Save changes", elem_classes="primary-btn")
                    delete_button = gr.Button("🗑️ Delete selected row", elem_classes="danger-btn")
                status = gr.Textbox(label="Status", interactive=False)
                refresh_data_btn.click(fetch_data, None, data_table)
                update_button.click(update_record, data_table, status)
                delete_button.click(delete_single_row, data_table, status)

        # ---------------------------------------------------------- Models
        with gr.Tab("🧠 Models"):
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes="card"):
                    gr.HTML('<div class="section-title">Train a new model</div><div class="hint">Compares Logistic Regression, Random Forest and Gradient Boosting and activates the best.</div>')
                    train_ratio_slider = gr.Slider(0.5, 0.95, value=0.8, step=0.05, label="Training split", info="Share of data used for training")
                    smote_checkbox = gr.Checkbox(value=True, label="Balance classes with SMOTE")
                    train_button = gr.Button("🏋️ Train model", elem_classes="primary-btn")
                    output_textbox = gr.Textbox(label="Training report", lines=12, interactive=False)
                    train_button.click(train_model_interface, [train_ratio_slider, smote_checkbox], output_textbox).then(dashboard_stats, None, kpi_html)
                with gr.Column(elem_classes="card"):
                    gr.HTML('<div class="section-title">Model registry</div><div class="hint">Choose which trained model makes predictions.</div>')
                    initial_models, initial_active = refresh_models_ui()
                    active_model_display = gr.Textbox(label="Active model", value=initial_active, interactive=False)
                    model_dropdown = gr.Dropdown(label="Switch to", choices=initial_models, value=initial_active if initial_active in initial_models else None)
                    with gr.Row():
                        activate_button = gr.Button("✅ Set active", elem_classes="primary-btn")
                        refresh_button = gr.Button("🔄 Refresh")
                    activation_output = gr.Textbox(label="Status", interactive=False)

                    def activate_model(model_name):
                        if not model_name:
                            return "Select a model first.", gr.update()
                        try:
                            set_active_model(model_name)
                            return f"✅ '{model_name}' is now active.", model_name
                        except Exception as e:
                            return f"❌ {e}", gr.update()

                    def refresh_model_list():
                        names, active = refresh_models_ui()
                        return gr.update(choices=names, value=active if active in names else None), active

                    activate_button.click(activate_model, model_dropdown, [activation_output, active_model_display]).then(dashboard_stats, None, kpi_html)
                    refresh_button.click(refresh_model_list, None, [model_dropdown, active_model_display])

        # ---------------------------------------------------------- Insights
        with gr.Tab("📊 Insights"):
            with gr.Column(elem_classes="card"):
                gr.HTML('<div class="section-title">What drives churn?</div><div class="hint">Feature analysis of the active model.</div>')
                summary_output = gr.Textbox(label="Model summary", lines=6, interactive=False)
                image_output = gr.Image(label="Feature analysis dashboard", interactive=False)
                viz_button = gr.Button("🔄 Generate insights", elem_classes="primary-btn")

                def refresh_viz():
                    try:
                        return model_summary()
                    except Exception as e:
                        return f"❌ Error: {e}", None
                viz_button.click(refresh_viz, None, [summary_output, image_output])

def _patient_url_ok(url: str) -> bool:
    """Gradio's built-in localhost check gives up after ~3s; be patient on slow machines."""
    import time, httpx
    for _ in range(30):
        try:
            if httpx.head(url, timeout=5, verify=False).status_code in (200, 301, 302, 303, 307, 308, 401):
                return True
        except Exception:
            pass
        time.sleep(1)
    return False


if __name__ == "__main__":
    from gradio import networking
    networking.url_ok = _patient_url_ok
    demo.launch(share=False, theme=THEME, css=CSS)
