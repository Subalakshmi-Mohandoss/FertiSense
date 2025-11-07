# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from catboost import CatBoostRegressor
import re

# -------------------------
# Config
# -------------------------
MODEL_DIR = "models"
JSON_FILE_1 = "json1.json"
JSON_FILE_2 = "json2.json"

# -------------------------
# Load model and scaler
# -------------------------
@st.cache_resource
def load_model_artifacts():
    reg_model = CatBoostRegressor()
    reg_model.load_model(f"{MODEL_DIR}/fertilizer_quantity_model.cbm")
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    encoders = joblib.load(f"{MODEL_DIR}/label_encoders.pkl")
    return reg_model, scaler, encoders

reg_model, scaler, encoders = load_model_artifacts()

# -------------------------
# Load and merge JSONs
# -------------------------
def normalize_json_keys(fert_json):
    normalized = {}
    for k, v in fert_json.items():
        normalized[k.strip().replace(" ", "_").replace("-", "_").lower()] = v
    return normalized

with open(JSON_FILE_1, "r") as f:
    fert_json_1 = normalize_json_keys(json.load(f))
with open(JSON_FILE_2, "r") as f:
    fert_json_2 = normalize_json_keys(json.load(f))

# Merge json2 over json1
fert_json = fert_json_1.copy()
fert_json.update(fert_json_2)

# -------------------------
# Preprocess input
# -------------------------
def preprocess_input(df, encoders, scaler):
    df_copy = df.copy()
    for col, le in encoders.items():
        if col in df_copy.columns:
            try:
                df_copy[col] = le.transform(df_copy[col].astype(str))
            except:
                df_copy[col] = 0
    missing_cols = set(scaler.feature_names_in_) - set(df_copy.columns)
    for c in missing_cols:
        df_copy[c] = 0
    df_copy = df_copy[scaler.feature_names_in_]
    scaled = scaler.transform(df_copy)
    return pd.DataFrame(scaled, columns=df_copy.columns)

# -------------------------
# Calculate fertilizer amounts dynamically
# -------------------------
def get_fertilizer_details(crop_name, area, production):
    crop_key = crop_name.strip().replace(" ", "_").replace("-", "_").lower()
    nutrients = fert_json.get(crop_key, {
        "Nutrients": {
            "Nitrogen": {"Fertilizer": "Urea", "Recommended_Amount_kg_per_hectare": 100, "Application_Timing": "Baseline"},
            "Phosphorus": {"Fertilizer": "DAP", "Recommended_Amount_kg_per_hectare": 50, "Application_Timing": "Baseline"},
            "Potassium": {"Fertilizer": "MOP", "Recommended_Amount_kg_per_hectare": 50, "Application_Timing": "Baseline"},
        }
    })["Nutrients"]

    # Scale by area and production
    factor = area / 100 * production / 1000
    fert_names = []
    table_data = []
    for nutrient, v in nutrients.items():
        amt = round(v["Recommended_Amount_kg_per_hectare"] * factor, 2)
        fert_names.append(f"{v['Fertilizer']} ({amt} kg/ha)")
        table_data.append({
            "Nutrient": nutrient,
            "Fertilizer": v["Fertilizer"],
            "Amount (kg/ha)": amt,
            "Timing": v.get("Application_Timing", "")
        })
    return ", ".join(fert_names), pd.DataFrame(table_data)

# -------------------------
# Streamlit UI
# -------------------------
st.title("🌾 Crop Fertilizer Recommendation System (CSV Batch Prediction)")

uploaded_file = st.file_uploader("Upload CSV file for predictions", type=["csv"])
if uploaded_file:
    test_df = pd.read_csv(uploaded_file)

    # Preprocess input
    input_scaled_df = preprocess_input(test_df, encoders, scaler)

    # Predict fertilizer quantity (overall, just for info)
    test_df["Predicted_Quantity"] = reg_model.predict(input_scaled_df)
    test_df["Predicted_Quantity"] = test_df["Predicted_Quantity"].apply(lambda x: max(0, x))

    # Assign suitable fertilizer and nutrient table
    fert_names_list = []
    nutrient_tables = []
    for idx, row in test_df.iterrows():
        fert_names, table = get_fertilizer_details(row["Crop"], row.get("Area",100), row.get("Production",1000))
        fert_names_list.append(fert_names)
        nutrient_tables.append(table)

    test_df["Fertilizer_Details"] = fert_names_list

    # Show results
    st.subheader("✅ Predicted Fertilizer Recommendations")
    st.dataframe(test_df)

    st.subheader("📖 Detailed Nutrient Table per Crop")
    for crop_name, table in zip(test_df["Crop"], nutrient_tables):
        st.markdown(f"**{crop_name}**")
        st.table(table)
