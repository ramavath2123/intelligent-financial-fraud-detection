import requests
import streamlit as st

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Intelligent Financial Fraud Detection")
st.caption("Educational demo — model output is a risk signal, not a confirmed fraud decision.")

api_url = st.sidebar.text_input("API URL", "http://127.0.0.1:8000")
st.subheader("Transaction features")
st.info("Enter the anonymized feature values expected by the trained Kaggle dataset. "
        "For a quick test, use a row from your held-out dataset.")
with st.form("transaction_form"):
    time_value = st.number_input("Time", value=10000.0)
    amount = st.number_input("Amount", min_value=0.0, value=100.0)
    values = {}
    cols = st.columns(4)
    for i in range(1, 29):
        with cols[(i - 1) % 4]:
            values[f"V{i}"] = st.number_input(f"V{i}", value=0.0, format="%.5f")
    submitted = st.form_submit_button("Analyse transaction", type="primary")

if submitted:
    payload = {"Time": time_value, "Amount": amount, **values}
    try:
        response = requests.post(f"{api_url}/predict", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        left, right = st.columns(2)
        left.metric("Risk score", f"{result['risk_score']}/100")
        right.metric("Risk level", result["risk_level"].upper())
        st.write("Model scores")
        st.json(result["model_scores"])
        st.caption(result["note"])
    except requests.RequestException as exc:
        st.error(f"Could not reach the API: {exc}")
