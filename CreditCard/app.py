import streamlit as st
import pandas as pd
import sys

from pathlib import Path

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

sys.path.append(str(BASE_DIR / "src"))

from predict import predict_churn, BEST_THRESHOLD


# ==========================================
# 2. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Card Churn Analytics",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 3. CUSTOM HEADER
# ==========================================

st.title("💳 Credit Card Churn Analytics")

st.markdown(
    """
    An AI-powered customer retention dashboard
    built using an Artificial Neural Network (ANN).
    
    Enter customer information to estimate their likelihood
    of leaving the bank.
    """
)

st.caption("Powered by PyTorch | Artificial Neural Network")

st.divider()


# ==========================================
# 4. SIDEBAR - MODEL INFORMATION
# ==========================================

with st.sidebar:

    st.title("⚙️ Model Information")

    st.markdown("### Model Details")

    st.write("**Algorithm:** Artificial Neural Network")

    st.write("**Framework:** PyTorch")

    st.write("**Architecture:** 12 → 64 → 32 → 1")

    st.write("**Hidden Activation:** ReLU")

    st.write("**Output:** Churn Probability")

    st.write(
        f"**Decision Threshold:** {BEST_THRESHOLD:.2f}"
    )

    st.divider()

    st.markdown("### About This Project")

    st.info(
        """
        This application uses a trained neural network
        to predict whether a bank customer is likely
        to leave the institution.
        """
    )

    st.caption("Credit Card Churn Prediction Project")


# ==========================================
# 5. CUSTOMER INFORMATION FORM
# ==========================================

st.subheader("👤 Customer Information")

st.write(
    "Provide the customer's details below."
)

with st.form("customer_information_form"):

    col1, col2 = st.columns(2)

    # --------------------------------------
    # LEFT COLUMN
    # --------------------------------------

    with col1:

        st.markdown("#### Financial Information")

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=650
        )

        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=120000.0,
            step=1000.0
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=100000.0,
            step=1000.0
        )

        num_products = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=4,
            value=2
        )

    # --------------------------------------
    # RIGHT COLUMN
    # --------------------------------------

    with col2:

        st.markdown("#### Personal Information")

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=42
        )

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"]
        )

        tenure = st.number_input(
            "Tenure (Years)",
            min_value=0,
            max_value=10,
            value=5
        )

    st.divider()

    col3, col4 = st.columns(2)

    with col3:

        has_card = st.selectbox(
            "Has Credit Card?",
            ["Yes", "No"]
        )

    with col4:

        active_member = st.selectbox(
            "Is Active Member?",
            ["Yes", "No"]
        )

    st.divider()

    predict_button = st.form_submit_button(
        "🔍 Predict Customer Churn",
        use_container_width=True
    )


# ==========================================
# 6. PREDICTION
# ==========================================

if predict_button:

    # Prepare customer data

    new_customer = pd.DataFrame([{

        "CreditScore": credit_score,

        "Gender": 1 if gender == "Male" else 0,

        "Age": age,

        "Tenure": tenure,

        "Balance": balance,

        "NumOfProducts": num_products,

        "HasCrCard": 1 if has_card == "Yes" else 0,

        "IsActiveMember": 1 if active_member == "Yes" else 0,

        "EstimatedSalary": estimated_salary,

        "Geography_France": 1 if geography == "France" else 0,

        "Geography_Germany": 1 if geography == "Germany" else 0,

        "Geography_Spain": 1 if geography == "Spain" else 0

    }])

    # Generate prediction

    result = predict_churn(new_customer)

    probability = result["churn_probability"]

    prediction = result["prediction"]


    # ======================================
    # 7. PREDICTION RESULTS
    # ======================================

    st.divider()

    st.subheader("📊 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            label="Churn Probability",
            value=f"{probability:.2f}%"
        )

    with col2:

        st.metric(
            label="Decision Threshold",
            value=f"{BEST_THRESHOLD * 100:.0f}%"
        )

    # Probability progress bar

    st.markdown("#### Churn Probability Indicator")

    st.progress(
        min(max(probability / 100, 0.0), 1.0)
    )


    # ======================================
    # 8. PREDICTION INTERPRETATION
    # ======================================

    st.subheader("🎯 Prediction Assessment")

    if prediction == 1:

        st.error(
            "⚠️ Customer is predicted to churn."
        )

    else:

        st.success(
            "✅ Customer is predicted to stay."
        )


    # ======================================
    # 9. CUSTOMER RISK CATEGORY
    # ======================================

    st.subheader("📌 Customer Risk Assessment")

    if probability < 30:

        st.success(
            "🟢 Low Risk"
        )

        risk_description = (
            "The predicted churn probability is relatively low."
        )

    elif probability < 60:

        st.warning(
            "🟡 Medium Risk"
        )

        risk_description = (
            "The customer has a moderate predicted churn probability."
        )

    else:

        st.error(
            "🔴 High Risk"
        )

        risk_description = (
            "The customer has a relatively high predicted churn probability."
        )

    st.write(risk_description)

    st.caption(
        "Risk categories are illustrative presentation bands. "
        "They are separate from the ANN's binary decision threshold "
        "and have not been independently calibrated."
    )


    # ======================================
    # 10. FOOTNOTE
    # ======================================

    st.divider()

    st.caption(
        """
        Disclaimer: Predictions are generated by a trained
        Artificial Neural Network and should be treated as
        estimates rather than guaranteed outcomes.
        """
    )


# ==========================================
# 11. APPLICATION FOOTER
# ==========================================

st.divider()

st.caption(
    "Credit Card Churn Analytics | Built with Python, "
    "PyTorch and Streamlit"
)