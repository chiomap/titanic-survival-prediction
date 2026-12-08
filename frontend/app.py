import streamlit as st
import requests
import os
from dotenv import load_dotenv

load_dotenv()

# API address - works both locally and on Streamlit Cloud
try:
    API_URL = st.secrets["API_URL"]
except:
    API_URL = os.getenv("API_URL")

if not API_URL:
    raise ValueError("API_URL is missing. Check your .env file or Streamlit secrets.")

PREDICT_URL =  f"{API_URL.rstrip("/")}/predict"

# page configuration
st.set_page_config(
    page_title="Titanic survival predictor",
    page_icon="🚢",
    layout="centered"
)

# application heading
st.title("🚢 Titanic Survival predictor")

st.write(
    "Enter passenger information below to predict "
    "whether the passenger would have survived."
)



# Passenger information form
with st.form("passenger_form"):

    st.subheader("Passenger Information")

    pclass = st.selectbox(
        "Passenger Class",
        [1, 2, 3]
    )

    sex = st.selectbox(
        "Gender",
        ["male", "female"]
    )

    age = st.number_input(
        "Age",
        min_value=0.0,
        max_value=100.0,
        value=25.0
    )

    sibsp = st.number_input(
        "Number of Siblings/Spouses",
        min_value=0,
        max_value=10,
        value=0
    )

    parch = st.number_input(
        "Number of Parents/Children",
        min_value=0,
        max_value=10,
        value=0
    )

    fare = st.number_input(
        "Ticket Fare",
        min_value=0.0,
        value=30.0
    )

    cabin = st.text_input(
        "Cabin (optional)"
    )

    embarked = st.selectbox(
        "Port of Embarkation",
        ["S", "C", "Q"]
    )

    submitted = st.form_submit_button(
        "Predict Survival"
    )



# Send information to the API
if submitted:

    passenger_data = {
        "Pclass": pclass,
        "Sex": sex,
        "Age": age,
        "SibSp": sibsp,
        "Parch": parch,
        "Fare": fare,
        "Cabin": cabin if cabin.strip() else None,
        "Embarked": embarked
    }

    try:

        with st.spinner("Getting prediction..."):

            response = requests.post(
                PREDICT_URL,
                json=passenger_data,
                timeout=30
            )

            response.raise_for_status()

            result = response.json()

        st.subheader("Prediction Result")

        if result["prediction"] == 1:
            st.success(
                "The model predicts that this passenger would have survived."
            )
        else:
            st.error(
                "The model predicts that this passenger would not have survived."
            )

    except requests.exceptions.RequestException as error:

        st.error(
            f"Could not connect to the prediction API: {error}"
        )