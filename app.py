import streamlit as st
import pickle
import numpy as np

# Adjust basic window specs
st.set_page_config(
    page_title="Employee Performance Estimator",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Employee Performance Predictor")
st.write("Complete the core metric inputs below to predict individual performance scores instantly.")
st.markdown("---")

# Safe cached dynamic framework implementation
@st.cache_resource
def fetch_ml_components():
    with open('elastic_net_model.pkl', 'rb') as f_model:
        model = pickle.load(f_model)
    with open('elastic_net_scaler.pkl', 'rb') as f_scaler:
        scaler = pickle.load(f_scaler)
    return model, scaler

try:
    elastic_model, data_scaler = fetch_ml_components()

    # Form clean responsive side-by-side components
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Background & Training")
        experience = st.number_input("Experience (Years)", min_value=0, max_value=50, value=5, step=1)
        
        # Original mapping: {'Master' : 2, 'High School' : 0, 'Bachelor' : 1, 'PhD' : 2}
        education_str = st.selectbox("Education Level", ["High School", "Bachelor", "Master", "PhD"], index=1)
        
        training_hours = st.number_input("Training Hours", min_value=0, max_value=500, value=40, step=5)
        attendance = st.slider("Attendance Rate (%)", min_value=0, max_value=100, value=90, step=1)

    with right_col:
        st.subheader("Metrics & Deliverables")
        projects = st.number_input("Projects Completed", min_value=0, max_value=100, value=5, step=1)
        client_rating = st.slider("Client Rating (Out of 5)", min_value=1.0, max_value=5.0, value=3.5, step=0.1)
        overtime = st.number_input("Overtime Hours Worked", min_value=0, max_value=200, value=10, step=1)

    st.subheader("Skill Matrix Evaluation")
    skill_col1, skill_col2, skill_col3 = st.columns(3)
    with skill_col1:
        teamwork = st.slider("Teamwork Score", min_value=1, max_value=10, value=7)
    with skill_col2:
        coding = st.slider("Coding Score", min_value=1, max_value=10, value=6)
    with skill_col3:
        communication = st.slider("Communication Score", min_value=1, max_value=10, value=7)

    st.markdown("---")

    if st.button("📈 Run Performance Calculation", type="primary", use_container_width=True):
        
        # Apply identical logic used during compilation inside your notebook
        # Feature Mapping Matrix:
        edu_mapping = {'High School': 0, 'Bachelor': 1, 'Master': 2, 'PhD': 2}
        mapped_edu = edu_mapping[education_str]
        
        # Level Mapping Array for the 11th Feature input 'Education_Level':
        edu_level_map = {'High School': 1, 'Bachelor': 2, 'Master': 3, 'PhD': 4}
        edu_level = edu_level_map[education_str]

        # Arrange metrics cleanly across the specific column structure of X:
        # 0: Experience, 1: Education, 2: Training Hours, 3: Attendance, 4: Projects Completed,
        # 5: Client Rating, 6: Teamwork Score, 7: Coding Score, 8: Communication Score, 
        # 9: Overtime Hours, 10: Education_Level
        raw_inputs = np.array([[
            experience, mapped_edu, training_hours, attendance, projects,
            client_rating, teamwork, coding, communication, overtime, edu_level
        ]])

        # Execute identical scalar vector transformations 
        scaled_inputs = data_scaler.transform(raw_inputs)
        
        # Infer predictive outcome matching original weights
        predicted_score = elastic_model.predict(scaled_inputs)[0]
        
        # Bound range limit thresholds symmetrically [0-100] matching data bounds
        normalized_score = min(max(predicted_score, 0.0), 100.0)

        st.success(f"### 🎯 Predicted Employee Performance Score: **{normalized_score:.2f}** / 100.0")

except FileNotFoundError:
    st.error("⚠️ **Application Asset Check Failed:** Confirm that both `elastic_net_model.pkl` and `elastic_net_scaler.pkl` files reside in your local working workspace folder directory.")
except Exception as err:
    st.error(f"Execution Error Handler Logged: {err}")