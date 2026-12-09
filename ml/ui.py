
import requests
import streamlit as st


API_URL = "http://localhost:8000/predict"

st.title("Iris Species Classifier") # <h1
st.write("Enter Measurments, realistic Data") # <p>

with st.form("iris_form"):  # <form>
    sw = st.number_input("sepal_width" , value=3.2)
    sl = st.number_input("sepal_length", value=4.2) # <input>
    pl = st.number_input("petal_length", value=2.2)
    pw = st.number_input("petal_width" , value=5.2)

    submitted = st.form_submit_button("Predict")

try: 

    if submitted:
        payload = {
                "sepal_length": sl,
                "sepal_width" : sw,
                "petal_length": pl,
                "petal_width" : pw
            }

        response = requests.post(API_URL, json=payload, timeout=10) # The Whole Story
        class_flower = response.json()["species"]

        st.success(f"The Class of such Flower is {class_flower}")
except Exception as e:
    st.error(f"Error: {e}")












