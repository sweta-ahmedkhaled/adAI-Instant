import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.title("Flower Classifier")
st.write("Enter measurements in centimetres.")

with st.form("prediction_form"): # groups inputs into one submission
    sepal_length = st.number_input("Sepal length", min_value=0.01, value=5.1) # collects a number
    sepal_width = st.number_input("Sepal width", min_value=0.01, value=3.5)
    petal_length = st.number_input("Petal length", min_value=0.01, value=1.4)
    petal_width = st.number_input("Petal width", min_value=0.01, value=0.2)

    submitted = st.form_submit_button("Predict")

if submitted: # triggers prediction only after submission
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=10) # sends JSON, matches the API’s field names.
        response.raise_for_status() # detects unsuccessful HTTP responses
        species = response.json()["species"] # reads the returned data.

    except requests.exceptions.RequestException:
        st.error(
            "Prediction failed. Check that the API is running "
            "and inputs are valid."
        )

    except (ValueError, KeyError, TypeError):
        st.error("The API returned an unexpected response.")

    else:
        st.success(f"Predicted species: {species}") # displays the prediction