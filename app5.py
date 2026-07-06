import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ----------------------------
# PAGE CONFIGURATION
# ----------------------------
st.set_page_config(
    page_title="Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# ----------------------------
# LOAD DATA
# ----------------------------
df = pd.read_csv("data.csv") 
model = pickle.load(open("model.pkl","rb"))
columns = pickle.load(open("columns.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))



# Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df = df.dropna()

# ----------------------------
# CUSTOM CSS
# ----------------------------
st.markdown("""
<style>

.stApp{
background-color:#EAF6FF;
}

[data-testid="stSidebar"]{
background:white;
}
            
[data-testid="stSidebar"] * {
    color: black !important;
}            

.block-container{
padding-top:1rem;
padding-left:2rem;
padding-right:2rem;
}

.main-title{
font-size:42px;
font-weight:bold;
text-align:center;
color:#0A4D8C;
}

.sub-title{
text-align:center;
color:gray;
font-size:18px;
margin-bottom:30px;
}

.metric-box{
background:white;
padding:20px;
border-radius:18px;
box-shadow:0px 3px 12px rgba(0,0,0,0.15);
text-align:center;
}

.metric-number{
font-size:34px;
font-weight:bold;
color:#0077B6;
}

.metric-title{
font-size:17px;
color:gray;
}
            
h1,h2,h3,h4,h5,h6{
color:#0A4D8C !important;
}

label{
color:black !important;
font-weight:bold;
}

div[data-baseweb="select"] > div{
    background:white !important;
    color:#0A4D8C !important;
    border:2px solid #87CEFA !important;
    border-radius:12px !important;
}

div[data-baseweb="input"] > div{
    background:white !important;
    color:#0A4D8C !important;
    border:2px solid #87CEFA !important;
    border-radius:12px !important;
}
              
/* Slider color */
.stSlider [data-baseweb="slider"] > div > div {
    background-color: #0077B6 !important;
}                                              

.chart-box{
background:white;
padding:20px;
border-radius:15px;
box-shadow:0px 2px 10px rgba(0,0,0,0.1);
margin-top:20px;
}

</style>
""",unsafe_allow_html=True)

# ----------------------------
# SIDEBAR
# ----------------------------
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png",
                 width = 120)
st.sidebar.title("Customer Churn")

page = st.sidebar.radio(
    "📌 Navigation",
    [
        "🏠 Dashboard",
        "🤖 Prediction",
        "📈 Business Insights"
    ]
)
st.sidebar.markdown("---")

st.sidebar.info("""
Customer Churn Prediction System

Developed using Streamlit
""")

# ----------------------------
# HEADER
# ----------------------------

if page == "🏠 Dashboard":

    st.markdown("""
    <div class="main-title">
    📊 Customer Churn Dashboard
    </div>
    """,unsafe_allow_html=True)

    st.markdown("""
    <div class="sub-title">
    Business Analytics Dashboard | Machine Learning Project
    </div>
    """,unsafe_allow_html=True)

    st.markdown("---")

    # ----------------------------
    # KPI VALUES
    # ----------------------------

    total_customers=len(df)

    churned = (df["Churn"] == 1).sum()
    
    active = (df["Churn"] == 0).sum()

    churn_rate=round((churned/total_customers)*100,2)

    avg_monthly=round(df["MonthlyCharges"].mean(),2)

    avg_tenure=round(df["tenure"].mean(),2)

    # ----------------------------
    # KPI CARDS
    # ----------------------------

    col1,col2,col3,col4=st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-box">
        <div class="metric-number">{total_customers}</div>
        <div class="metric-title">Total Customers</div>
        </div>
        """,unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-box">
        <div class="metric-number">{active}</div>
        <div class="metric-title">Active Customers</div>
        </div>
        """,unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-box">
        <div class="metric-number">{churned}</div>
        <div class="metric-title">Churned Customers</div>
        </div>
        """,unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-box">
        <div class="metric-number">{churn_rate}%</div>
        <div class="metric-title">Churn Rate</div>
        </div>
        """,unsafe_allow_html=True)

    st.write("")

    col5,col6=st.columns(2)

    with col5:
        st.info(f"💰 Average Monthly Charges : **${avg_monthly}**")

    with col6:
        st.info(f"📅 Average Customer Tenure : **{avg_tenure} Months**")

    st.markdown("---")

# ==========================================
# PAGE 2 : CUSTOMER CHURN PREDICTION
# ==========================================

# ==========================================
# CUSTOMER INPUT
# ==========================================

col1, col2 = st.columns(2)

with col1:

    st.subheader("👤 Personal Information")

    gender = st.radio(
        "Gender",
        ["Male", "Female"],
        horizontal=True
    )

    senior = st.radio(
        "Senior Citizen",
        ["No", "Yes"],
        horizontal=True
    )

    partner = st.radio(
        "Partner",
        ["No", "Yes"],
        horizontal=True
    )

    dependents = st.radio(
        "Dependents",
        ["No", "Yes"],
        horizontal=True
    )

    phone = st.radio(
        "Phone Service",
        ["No", "Yes"],
        horizontal=True
    )

    paperless = st.radio(
        "Paperless Billing",
        ["No", "Yes"],
        horizontal=True
    )

with col2:

    st.subheader("🌐 Internet & Services")

    multiple = st.selectbox(
        "Multiple Lines",
        ["No", "Yes", "No phone service"]
    )

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

    security = st.selectbox(
        "Online Security",
        ["No", "Yes"]
    )

    backup = st.selectbox(
        "Online Backup",
        ["No", "Yes"]
    )

    protection = st.selectbox(
        "Device Protection",
        ["No", "Yes"]
    )

    support = st.selectbox(
        "Tech Support",
        ["No", "Yes"]
    )

    tv = st.selectbox(
        "Streaming TV",
        ["No", "Yes"]
    )

    movies = st.selectbox(
        "Streaming Movies",
        ["No", "Yes"]
    )

st.markdown("---")

col3, col4 = st.columns(2)

with col3:

    st.subheader("📄 Contract Details")

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

with col4:

    st.subheader("💰 Billing Details")

    tenure = st.number_input(
        "Tenure (Months)",
        min_value=0,
        max_value=72,
        value=12
    )

    monthly = st.number_input(
        "Monthly Charges",
        min_value=0.0,
        value=50.0
    )

    total = st.number_input(
        "Total Charges",
        min_value=0.0,
        value=500.0
    )

st.markdown("")

predict = st.button(
    "🔍 Predict Churn",
    use_container_width=True,
    key = "predict_churn_button"

)

multiple_map = {
    "No": 0,
    "Yes": 1,
    "No phone service": 2
}

internet_map = {
    "DSL": 0,
    "Fiber optic": 1,
    "No": 2
}

binary_map = {"No": 0, "Yes": 1}

contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

payment_map = {
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer (automatic)": 2,
    "Credit card (automatic)": 3
}
if predict:

    gender = 1 if gender == "Male" else 0
    senior = 1 if senior == "Yes" else 0
    partner = 1 if partner == "Yes" else 0
    dependents = 1 if dependents == "Yes" else 0
    phone = 1 if phone == "Yes" else 0
    paperless = 1 if paperless == "Yes" else 0

    input_dict = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "PaperlessBilling": paperless,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaymentMethod": payment
    }

    input_df = pd.DataFrame([input_dict])

    input_df = pd.get_dummies(input_df)

    input_df = input_df.reindex(columns=columns, fill_value=0)
    input_df[["tenure", "MonthlyCharges", "TotalCharges"]] = scaler.transform(
    input_df[["tenure", "MonthlyCharges", "TotalCharges"]]
)

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.error("❌ Customer WILL CHURN")
    else:
        st.success("✅ Customer will NOT CHURN")

