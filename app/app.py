import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Telco Churn Analytics",
    page_icon="📊",
    layout="wide"
)

# --- STYLING ---
st.markdown("""
    <style>
    .main {
        background-color: #f5f7f9;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #ff4b4b;
        color: white;
    }
    </style>
    """, unsafe_allow_html=True)

# --- LOAD ASSETS ---
@st.cache_resource
def load_model():
    # Paths according to your folder structure
    model = joblib.load('models/churn_model.pkl')
    columns = joblib.load('models/model_columns.pkl')
    return model, columns

try:
    model, model_columns = load_model()
except Exception as e:
    st.error(f"Error loading model assets: {e}")
    st.stop()

# --- HEADER ---
st.title("📊 Customer Churn Prediction Dashboard")
st.markdown("Identify high-risk customers and take proactive retention steps.")
st.divider()

# --- SIDEBAR INPUTS ---
st.sidebar.header("📋 Customer Demographics & Services")

def get_user_input():
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        gender = st.selectbox('Gender', ['Male', 'Female'])
        senior = st.selectbox('Senior Citizen', [0, 1])
        partner = st.selectbox('Partner', ['Yes', 'No'])
    with col2:
        dependents = st.selectbox('Dependents', ['Yes', 'No'])
        paperless = st.selectbox('Paperless Billing', ['Yes', 'No'])
        phone = st.selectbox('Phone Service', ['Yes', 'No'])

    st.sidebar.divider()
    st.sidebar.subheader("💳 Contract & Billing")
    tenure = st.sidebar.slider('Tenure (Months)', 0, 72, 12)
    contract = st.sidebar.selectbox('Contract Type', ['Month-to-month', 'One year', 'Two year'])
    payment = st.sidebar.selectbox('Payment Method', 
                                  ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
    monthly = st.sidebar.number_input('Monthly Charges ($)', 0.0, 200.0, 65.0)
    total = st.sidebar.number_input('Total Charges ($)', 0.0, 10000.0, 500.0)

    st.sidebar.divider()
    st.sidebar.subheader("🌐 Internet Services")
    internet = st.sidebar.selectbox('Internet Service', ['DSL', 'Fiber optic', 'No'])
    security = st.sidebar.selectbox('Online Security', ['Yes', 'No'])
    backup = st.sidebar.selectbox('Online Backup', ['Yes', 'No'])
    protection = st.sidebar.selectbox('Device Protection', ['Yes', 'No'])
    support = st.sidebar.selectbox('Tech Support', ['Yes', 'No'])
    streaming_tv = st.sidebar.selectbox('Streaming TV', ['Yes', 'No'])
    streaming_movie = st.sidebar.selectbox('Streaming Movies', ['Yes', 'No'])

    # Prepare data for prediction
    data = {
        'gender': 1 if gender == 'Male' else 0,
        'SeniorCitizen': senior,
        'Partner': 1 if partner == 'Yes' else 0,
        'Dependents': 1 if dependents == 'Yes' else 0,
        'tenure': tenure,
        'PhoneService': 1 if phone == 'Yes' else 0,
        'MultipleLines': 0, # Assumed 'No' for simplicity, can be added if needed
        'OnlineSecurity': 1 if security == 'Yes' else 0,
        'OnlineBackup': 1 if backup == 'Yes' else 0,
        'DeviceProtection': 1 if protection == 'Yes' else 0,
        'TechSupport': 1 if support == 'Yes' else 0,
        'StreamingTV': 1 if streaming_tv == 'Yes' else 0,
        'StreamingMovies': 1 if streaming_movie == 'Yes' else 0,
        'PaperlessBilling': 1 if paperless == 'Yes' else 0,
        'MonthlyCharges': monthly,
        'TotalCharges': total,
        'InternetService_Fiber optic': 1 if internet == 'Fiber optic' else 0,
        'InternetService_No': 1 if internet == 'No' else 0,
        'Contract_One year': 1 if contract == 'One year' else 0,
        'Contract_Two year': 1 if contract == 'Two year' else 0,
        'PaymentMethod_Credit card (automatic)': 1 if payment == 'Credit card (automatic)' else 0,
        'PaymentMethod_Electronic check': 1 if payment == 'Electronic check' else 0,
        'PaymentMethod_Mailed check': 1 if payment == 'Mailed check' else 0,
    }
    return pd.DataFrame(data, index=[0])

input_df = get_user_input()

# --- MAIN CONTENT ---
col_main, col_res = st.columns([2, 1])

with col_main:
    st.subheader("Customer Profile Summary")
    st.dataframe(input_df, use_container_width=True)
    
    st.info("💡 **Strategy:** Customers with Month-to-month contracts and Fiber Optic service tend to have higher churn rates.")

with col_res:
    st.subheader("Prediction Result")
    if st.button('Run Analysis'):
        # Align columns with model
        final_df = input_df.reindex(columns=model_columns, fill_value=0)
        
        prediction = model.predict(final_df)[0]
        probability = model.predict_proba(final_df)[0][1]

        if prediction == 1:
            st.error(f"### ⚠️ HIGH RISK")
            st.metric("Churn Probability", f"{probability*100:.1f}%")
            st.write("This customer is likely to leave. Action: Offer a long-term contract discount.")
        else:
            st.success(f"### ✅ LOW RISK")
            st.metric("Churn Probability", f"{probability*100:.1f}%")
            st.write("Customer loyalty is stable. Action: Up-sell premium features.")

# --- FOOTER ---
st.divider()
st.caption("Built with ❤️ by Shubham | Tech Stack: Python, XGBoost, Streamlit")