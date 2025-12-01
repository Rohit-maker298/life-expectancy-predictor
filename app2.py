import streamlit as st
import pandas as pd
import pickle
from tensorflow.keras.models import load_model

# Load model and preprocessors
@st.cache_resource
def load_model_files():
    model = load_model('life_expectancy_model.h5')
    
    with open('country_encoder.pkl', 'rb') as f:
        country_encoder = pickle.load(f)
    with open('status_encoder.pkl', 'rb') as f:
        status_encoder = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    with open('scaled_columns.pkl', 'rb') as f:
        scaled_columns = pickle.load(f)
    
    return model, country_encoder, status_encoder, scaler, feature_names, scaled_columns

# Main app
st.title("🏥 Life Expectancy Predictor")

# Load everything
model, country_encoder, status_encoder, scaler, feature_names, scaled_columns = load_model_files()

# Input fields
col1, col2 = st.columns(2)

with col1:
    country = st.selectbox("Country", country_encoder.classes_)
    status = st.selectbox("Status", status_encoder.classes_)
    year = st.slider("Year", 2000, 2020, 2015)
    adult_mortality = st.number_input("Adult Mortality", 0, 1000, 150)
    alcohol = st.number_input("Alcohol Consumption", 0.0, 20.0, 5.0)
    gdp = st.number_input("GDP per capita", 0, 100000, 5000)

with col2:
    schooling = st.number_input("Years of Schooling", 0.0, 25.0, 12.0)
    bmi = st.number_input("Average BMI", 10.0, 50.0, 25.0)
    hepatitis_b = st.number_input("Hepatitis B (%)", 0, 100, 90)
    income_composition = st.number_input("Income Composition", 0.0, 1.0, 0.7)
    population = st.number_input("Population", 1000, 1000000000, 10000000)
    hiv_aids = st.number_input("HIV/AIDS per 1000", 0.0, 50.0, 1.0)

# Predict button
if st.button("Predict Life Expectancy"):
    # Create input data
    input_data = {
        'Year': year, 'Adult Mortality': adult_mortality, 'infant deaths': 10,
        'Alcohol': alcohol, 'percentage expenditure': 5.0, 'Hepatitis B': hepatitis_b,
        'Measles ': 100, ' BMI ': bmi, 'under-five deaths ': 20,
        'Polio': 90, 'Total expenditure': 6.0, 'Diphtheria ': 90,
        ' HIV/AIDS': hiv_aids, 'GDP': gdp, 'Population': population,
        ' thinness  1-19 years': 5.0, ' thinness 5-9 years': 5.0,
        'Income composition of resources': income_composition, 'Schooling': schooling,
        'Country': country_encoder.transform([country])[0],
        'Status': status_encoder.transform([status])[0]
    }
    
    # Prepare data
    input_df = pd.DataFrame([input_data])
    input_df = input_df.reindex(columns=feature_names, fill_value=0)
    input_df[scaled_columns] = scaler.transform(input_df[scaled_columns])
    
    # Make prediction
    prediction = model.predict(input_df, verbose=0)[0][0]
    
    # Show result
    st.success(f"🎯 Predicted Life Expectancy: **{prediction:.1f} years**")
    
    if prediction >= 75:
        st.info("😊 This is above the global average!")
    elif prediction >= 65:
        st.info("📊 This is around the global average.")
    else:
        st.warning("📈 This suggests room for improvement in health indicators.")