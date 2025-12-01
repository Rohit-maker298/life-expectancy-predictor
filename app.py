import streamlit as st
import pandas as pd
import numpy as np
import pickle
from tensorflow.keras.models import load_model
import plotly.graph_objects as go
import plotly.express as px

# Set page config
st.set_page_config(
    page_title="Life Expectancy Predictor",
    page_icon="🏥",
    layout="wide"
)

# Cache the model loading to improve performance
@st.cache_resource
def load_trained_model():
    """Load the trained model and preprocessors"""
    try:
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
    except Exception as e:
        st.error(f"Error loading model files: {e}")
        return None, None, None, None, None, None

# Main app
def main():
    st.title("🏥 Life Expectancy Predictor")
    st.markdown("### Predict life expectancy based on health and socio-economic factors")
    
    # Load model and preprocessors
    model, country_encoder, status_encoder, scaler, feature_names, scaled_columns = load_trained_model()
    
    if model is None:
        st.error("Could not load the model. Please make sure all model files are in the same directory.")
        return
    
    # Create two columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📍 Basic Information")
        
        # Get available countries and statuses from encoders
        countries = list(country_encoder.classes_)
        statuses = list(status_encoder.classes_)
        
        country = st.selectbox("Country", options=countries, index=0)
        status = st.selectbox("Development Status", options=statuses, index=0)
        year = st.slider("Year", min_value=2000, max_value=2020, value=2015)
        
        st.subheader("💊 Health Indicators")
        adult_mortality = st.number_input("Adult Mortality (per 1000)", min_value=0, max_value=1000, value=150)
        infant_deaths = st.number_input("Infant Deaths", min_value=0, max_value=2000, value=10)
        alcohol = st.number_input("Alcohol Consumption (liters per capita)", min_value=0.0, max_value=20.0, value=5.0)
        hepatitis_b = st.number_input("Hepatitis B Immunization (%)", min_value=0, max_value=100, value=90)
        bmi = st.number_input("Average BMI", min_value=10.0, max_value=50.0, value=25.0)
        
    with col2:
        st.subheader("💰 Economic Indicators")
        percentage_expenditure = st.number_input("Health Expenditure (% of GDP)", min_value=0.0, max_value=20.0, value=5.0)
        gdp = st.number_input("GDP per capita (USD)", min_value=0, max_value=100000, value=5000)
        total_expenditure = st.number_input("Government Health Expenditure (%)", min_value=0.0, max_value=20.0, value=6.0)
        
        st.subheader("🎓 Social Indicators")
        schooling = st.number_input("Years of Schooling", min_value=0.0, max_value=25.0, value=12.0)
        income_composition = st.number_input("Income Composition of Resources", min_value=0.0, max_value=1.0, value=0.7)
        population = st.number_input("Population", min_value=1000, max_value=1500000000, value=10000000)
        
        st.subheader("🦠 Disease Indicators")
        measles = st.number_input("Measles Cases", min_value=0, max_value=100000, value=100)
        under_five_deaths = st.number_input("Under-five Deaths", min_value=0, max_value=3000, value=20)
        polio = st.number_input("Polio Immunization (%)", min_value=0, max_value=100, value=90)
        diphtheria = st.number_input("Diphtheria Immunization (%)", min_value=0, max_value=100, value=90)
        hiv_aids = st.number_input("HIV/AIDS Deaths (per 1000)", min_value=0.0, max_value=50.0, value=1.0)
        thinness_1_19 = st.number_input("Thinness 1-19 years (%)", min_value=0.0, max_value=30.0, value=5.0)
        thinness_5_9 = st.number_input("Thinness 5-9 years (%)", min_value=0.0, max_value=30.0, value=5.0)
    
    # Prediction button
    st.markdown("---")
    if st.button("🔮 Predict Life Expectancy", type="primary"):
        try:
            # Create input dataframe
            input_data = {
                'Year': year,
                'Adult Mortality': adult_mortality,
                'infant deaths': infant_deaths,
                'Alcohol': alcohol,
                'percentage expenditure': percentage_expenditure,
                'Hepatitis B': hepatitis_b,
                'Measles ': measles,
                ' BMI ': bmi,
                'under-five deaths ': under_five_deaths,
                'Polio': polio,
                'Total expenditure': total_expenditure,
                'Diphtheria ': diphtheria,
                ' HIV/AIDS': hiv_aids,
                'GDP': gdp,
                'Population': population,
                ' thinness  1-19 years': thinness_1_19,
                ' thinness 5-9 years': thinness_5_9,
                'Income composition of resources': income_composition,
                'Schooling': schooling,
                'Country': country_encoder.transform([country])[0],
                'Status': status_encoder.transform([status])[0]
            }
            
            # Create DataFrame
            input_df = pd.DataFrame([input_data])
            
            # Ensure columns are in the same order as training
            input_df = input_df.reindex(columns=feature_names, fill_value=0)
            
            # Scale the numerical features
            input_df[scaled_columns] = scaler.transform(input_df[scaled_columns])
            
            # Make prediction
            prediction = model.predict(input_df, verbose=0)
            predicted_life_expectancy = prediction[0][0]
            
            # Display results
            st.success("Prediction Complete!")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric(
                    label="Predicted Life Expectancy",
                    value=f"{predicted_life_expectancy:.1f} years"
                )
            
            with col2:
                # Provide context based on prediction
                if predicted_life_expectancy >= 80:
                    context = "Excellent 🌟"
                    color = "green"
                elif predicted_life_expectancy >= 70:
                    context = "Good 👍"
                    color = "blue"
                elif predicted_life_expectancy >= 60:
                    context = "Average 📊"
                    color = "orange"
                else:
                    context = "Needs Improvement 📈"
                    color = "red"
                
                st.metric(
                    label="Assessment",
                    value=context
                )
            
            with col3:
                # Show global average for comparison
                st.metric(
                    label="Global Average",
                    value="72.0 years",
                    delta=f"{predicted_life_expectancy - 72.0:.1f}"
                )
            
            # Create a gauge chart
            fig = go.Figure(go.Indicator(
                mode = "gauge+number+delta",
                value = predicted_life_expectancy,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Life Expectancy (Years)"},
                delta = {'reference': 72.0},
                gauge = {
                    'axis': {'range': [None, 90]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 70], 'color': "yellow"},
                        {'range': [70, 80], 'color': "orange"},
                        {'range': [80, 90], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 90
                    }
                }
            ))
            
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
            
            # Feature importance insights
            st.subheader("💡 Key Insights")
            st.markdown(f"""
            **Your prediction of {predicted_life_expectancy:.1f} years is influenced by:**
            - **Economic factors**: GDP per capita (${gdp:,}) and health expenditure
            - **Education**: {schooling} years of schooling
            - **Health indicators**: Adult mortality rate and immunization coverage
            - **Development status**: {status} country classification
            """)
            
        except Exception as e:
            st.error(f"Error making prediction: {e}")
            st.info("Please check that all input values are reasonable and try again.")
    
    # Add information section
    st.markdown("---")
    with st.expander("ℹ️ About this App"):
        st.markdown("""
        This app uses a **Neural Network** model trained on World Health Organization data to predict life expectancy.
        
        **How it works:**
        1. Input health, economic, and social indicators
        2. The model processes these factors using trained patterns
        3. Get a prediction with context and insights
        
        **Model Performance:**
        - Trained on data from 2000-2015
        - Uses 20+ health and socio-economic indicators
        - Neural network with 3 hidden layers
        
        **Note:** This is for educational purposes. Actual life expectancy depends on many complex factors.
        """)

if __name__ == "__main__":
    main()