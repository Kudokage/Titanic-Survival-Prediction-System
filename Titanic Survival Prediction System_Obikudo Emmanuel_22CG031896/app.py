import streamlit as st
import pickle
import numpy as np

# Load the Titanic Brain
with open('model/titanic_survival_model.pkl', 'rb') as f:
    model = pickle.load(f)

st.title("🚢 Titanic Survival Predictor")

# Input Fields
pclass = st.selectbox("Ticket Class (1st, 2nd, 3rd)", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 100, 25)
sibsp = st.number_input("Siblings/Spouses Aboard", 0, 10, 0)
fare = st.number_input("Ticket Fare", 0.0, 500.0, 32.0)

# Convert sex to numbers like we did in training
sex_num = 0 if sex == "male" else 1

if st.button("Predict Survival"):
    data = np.array([[pclass, sex_num, age, sibsp, fare]])
    prediction = model.predict(data)
    
    if prediction[0] == 1:
        st.success("The passenger likely SURVIVED.")
    else:
        st.error("The passenger likely DID NOT SURVIVE.")