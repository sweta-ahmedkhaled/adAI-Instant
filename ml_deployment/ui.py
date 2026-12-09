
import requests
import streamlit as st

# FastAPI prediction endpoint
API_URL = "http://127.0.0.1:8000/predict"

# Display application title and instructions
st.title("Flower Classifier")
st.write("Enter measurements in centimetres.")

# Group inputs into one form submission
with st.form("prediction_form"):
    sepal_length = st.number_input("Sepal length", min_value=0.01, value=5.1)
    sepal_width = st.number_input("Sepal width", min_value=0.01, value=3.5)
    petal_length = st.number_input("Petal length", min_value=0.01, value=1.4)
    petal_width = st.number_input("Petal width", min_value=0.01, value=0.2)

    submitted = st.form_submit_button("Predict")

# Execute prediction only after form submission
if submitted:

    # Prepare JSON payload using the field names expected by FastAPI
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }

    try:
        # Send measurements to FastAPI; timeout prevents waiting indefinitely
        response = requests.post(API_URL, json=payload, timeout=10)

        # Raise an exception for HTTP error responses (4xx/5xx)
        response.raise_for_status()

        # Parse JSON response and extract predicted species
        species = response.json()["species"]

    except requests.exceptions.RequestException:
        # Handle connection, timeout and HTTP errors
        st.error(
            "Prediction failed. Check that the API is running "
            "and inputs are valid."
        )

    except (ValueError, KeyError, TypeError):
        # Handle malformed JSON or unexpected response structure
        st.error("The API returned an unexpected response.")

    else:
        # Display successful prediction
        st.success(f"Predicted species: {species}")
