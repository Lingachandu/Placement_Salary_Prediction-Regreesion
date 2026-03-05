import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Set page config
st.set_page_config(page_title="Placement Salary Predictor", layout="centered")

# Custom CSS for premium look
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #007bff;
        color: white;
        font-weight: bold;
    }
    .title {
        text-align: center;
        color: #1e3d59;
        font-family: 'Inter', sans-serif;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("🚀 Placement Salary Prediction System")
st.markdown("Enter the student's details below to predict the estimated salary (LPA).")

# Load the model
try:
    with open('model_pipeline.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    st.error("Model file not found. Please run the training script first.")
    st.stop()

# Create 2 columns for inputs
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    age = st.number_input("Age", min_value=18, max_value=30, value=22)
    city_tier = st.selectbox("City Tier", ["Tier 1", "Tier 2", "Tier 3"])
    ssc_percentage = st.slider("SSC Percentage", 0.0, 100.0, 75.0)
    ssc_board = st.selectbox("SSC Board", ["State", "CBSE", "ICSE"])
    hsc_percentage = st.slider("HSC Percentage", 0.0, 100.0, 75.0)
    hsc_board = st.selectbox("HSC Board", ["State", "CBSE", "ICSE"])
    hsc_stream = st.selectbox("HSC Stream", ["Science", "Commerce", "Arts"])

with col2:
    degree_percentage = st.slider("Degree Percentage", 0.0, 100.0, 70.0)
    degree_field = st.selectbox("Degree Field", ["Engineering", "Business", "Arts", "Science", "Other"])
    mba_percentage = st.slider("MBA Percentage", 0.0, 100.0, 0.0)
    specialization = st.selectbox("MBA Specialization", ["None", "Marketing & Finance", "Finance & HR", "Marketing & HR"])
    internships_count = st.number_input("Internships", 0, 10, 1)
    projects_count = st.number_input("Projects", 0, 20, 2)
    work_exp = st.number_input("Work Experience (Months)", 0, 120, 0)
    technical_skills = st.slider("Technical Skills Score", 0.0, 10.0, 5.0)

# Additional Fields based on dataset
soft_skills = st.slider("Soft Skills Score", 0.0, 10.0, 5.0)
aptitude_score = st.slider("Aptitude Score", 0.0, 100.0, 50.0)
communication_score = st.slider("Communication Score", 0.0, 10.0, 5.0)

extracurricular = st.number_input("Extracurricular Activities Score", 0, 10, 2)
backlogs = st.number_input("Backlogs", 0, 10, 0)
leadership = st.number_input("Leadership Roles", 0, 5, 0)
certifications = st.number_input("Certifications Count", 0, 10, 1)

if st.button("Predict Salary"):
    # Create a dataframe for prediction
    input_data = pd.DataFrame([{
        'gender': gender,
        'age': age,
        'city_tier': city_tier,
        'ssc_percentage': ssc_percentage,
        'ssc_board': ssc_board,
        'hsc_percentage': hsc_percentage,
        'hsc_board': hsc_board,
        'hsc_stream': hsc_stream,
        'degree_percentage': degree_percentage,
        'degree_field': degree_field,
        'mba_percentage': mba_percentage,
        'specialization': specialization,
        'internships_count': internships_count,
        'projects_count': projects_count,
        'certifications_count': certifications,
        'technical_skills_score': technical_skills,
        'soft_skills_score': soft_skills,
        'aptitude_score': aptitude_score,
        'communication_score': communication_score,
        'work_experience_months': work_exp,
        'leadership_roles': leadership,
        'extracurricular_activities': extracurricular,
        'backlogs': backlogs
    }])
    
    # Predict
    prediction = model.predict(input_data)[0]
    
    st.success(f"### Predicted Salary: ₹{prediction:.2f} LPA")
    st.balloons()
