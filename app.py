import pandas as pd
import numpy as np
import joblib
import streamlit as st

model = joblib.load('models/xgb_grid.pkl')
scaler=joblib.load('models/scaler.pkl')


st.title("Loan Prediction")
st.divider()

married=st.selectbox("Select Married",['Married','Not Married'])
ApplicantIncome=st.number_input("Enter Applicant Income",150,10000,350)
Education=st.selectbox("Select Education",['Graduate','Not Graduate'])
LoanAmount=st.number_input("Enter Loan Amount",0,150,30)
Credit_History=st.selectbox("Select Credit History", [1.0, 0.0])

if st.button("Predict"):

    married_value = 1 if married == "Married" else 0
    education_value = 0 if Education == "Graduate" else 1


    input_data = pd.DataFrame([{
        "Married": married_value,
        "ApplicantIncome": ApplicantIncome,
        "Education": education_value,
        "LoanAmount": LoanAmount,
        "Credit_History": Credit_History
    }])


    input_scaled = scaler.transform(input_data)


    prediction = model.predict(input_scaled)[0]


    if prediction == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Not Approved")
    proba = model.predict_proba(input_scaled)[0][1]
    st.write(f"Approval Probability: {proba:.2f}")