# Loan Prediction App (Streamlit + XGBoost)

This project is an end-to-end machine learning application for predicting loan approval status using a trained XGBoost model and an interactive Streamlit interface.

### Overview

The application allows users to input applicant information such as marital status, income, education, loan amount, and credit history, and returns a prediction indicating whether the loan is likely to be approved.

The model is trained using supervised learning techniques and deployed with a lightweight web interface.

### Features
Interactive UI using Streamlit
Real-time prediction
Data preprocessing using StandardScaler
Trained XGBoost model for classification
Simple and clean user input workflow
### Technologies Used
Python
Pandas / NumPy
Scikit-learn
XGBoost
Streamlit
Joblib
### Input Features
Married (Yes / No)
Applicant Income
Education (Graduate / Not Graduate)
Loan Amount
Credit History (1.0 / 0.0)

### How to Run
Install dependencies:
pip install -r requirements.txt
Run the app:
streamlit run app.py
### Model Pipeline
Data Cleaning
Label Encoding
Feature Scaling
Train/Test Split
Model Training (XGBoost)
Hyperparameter Tuning (GridSearchCV)
Model Serialization (joblib)

### Author

Mohammadreza Gharahgozlee
Python Developer | Data Analyst | Machine Learning

GitHub: https://github.com/rezagharahgozli