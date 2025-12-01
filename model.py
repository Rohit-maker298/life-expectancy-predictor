import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import pickle
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential

# Load data
data = pd.read_csv(r"C:\Users\hp\Desktop\Life Expectancy App\Life Expectancy App\data\Life Expectancy Data (1).csv")
print("Data loaded successfully!")
print(f"Shape: {data.shape}")
print(f"Columns: {data.columns.tolist()}")

# Handle missing values
imputer = SimpleImputer(missing_values=np.nan, strategy='median', fill_value=None)

# List of columns to impute
columns_to_impute = [
    'Life expectancy ', 'Adult Mortality', 'Alcohol', 'Hepatitis B', ' BMI ',
    'Polio', 'Total expenditure', 'Diphtheria ', 'GDP', 'Population',
    ' thinness  1-19 years', ' thinness 5-9 years', 
    'Income composition of resources', 'Schooling'
]

for col in columns_to_impute:
    if col in data.columns:
        data[col] = imputer.fit_transform(data[[col]]).flatten()
    else:
        print(f"Warning: Column '{col}' not found in data")

# Handle outliers
cols_to_handle_outliers = [
    'Adult Mortality', 'infant deaths', 'Alcohol', 'percentage expenditure',
    'Hepatitis B', 'Measles ', ' BMI ', 'under-five deaths ', 'Polio',
    'Total expenditure', 'Diphtheria ', ' HIV/AIDS', 'GDP', 'Population',
    ' thinness  1-19 years', ' thinness 5-9 years',
    'Income composition of resources', 'Schooling'
]

for col_name in cols_to_handle_outliers:
    if col_name in data.columns:
        q1 = data[col_name].quantile(0.25)
        q3 = data[col_name].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        data[col_name] = np.where(
            (data[col_name] > upper_bound) | (data[col_name] < lower_bound), 
            data[col_name].mean(), 
            data[col_name]
        )

# Encode categorical variables BEFORE splitting features and target
# Create separate encoders for each categorical column
country_encoder = LabelEncoder()
status_encoder = LabelEncoder()

# Fit and transform categorical columns
data['Country_encoded'] = country_encoder.fit_transform(data['Country'])
data['Status_encoded'] = status_encoder.fit_transform(data['Status'])

# Create feature matrix X and target vector y
# Use encoded columns and drop original categorical columns
X = data.drop(['Life expectancy ', 'Country', 'Status'], axis=1)
y = data['Life expectancy ']

# Rename encoded columns for clarity
X = X.rename(columns={'Country_encoded': 'Country', 'Status_encoded': 'Status'})

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Feature columns: {X.columns.tolist()}")

# Scale numerical features
cols_to_scale = [
    'Year', 'Adult Mortality', 'infant deaths', 'Alcohol', 'percentage expenditure', 
    'Hepatitis B', 'Measles ', ' BMI ', 'under-five deaths ', 'Polio', 
    'Total expenditure', 'Diphtheria ', ' HIV/AIDS', 'GDP', 'Population',
    ' thinness  1-19 years', ' thinness 5-9 years',
    'Income composition of resources', 'Schooling'
]

# Only scale columns that exist in X
cols_to_scale = [col for col in cols_to_scale if col in X.columns]

scaler = MinMaxScaler()
X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])

# Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")

# Build the model
model = Sequential([
    Dense(64, activation='relu', input_dim=X.shape[1]),  # Use actual feature count
    Dense(64, activation='relu'),
    Dense(64, activation='relu'),
    Dense(1, activation='linear')
])

model.compile(optimizer='adam', loss='mean_squared_error', 
              metrics=['mean_absolute_error', 'mean_squared_error'])

# Train the model
print("Training model...")
history = model.fit(X_train, y_train, epochs=150, validation_split=0.2, verbose=1)

# Make predictions
y_pred = model.predict(X_test)

# Calculate R² score
r2 = r2_score(y_test, y_pred)
print(f"R² Score: {r2:.4f}")

# Save the model and preprocessors
print("Saving model and preprocessors...")
model.save('life_expectancy_model.h5')

# Save encoders and scaler
with open('country_encoder.pkl', 'wb') as f:
    pickle.dump(country_encoder, f)

with open('status_encoder.pkl', 'wb') as f:
    pickle.dump(status_encoder, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

# Save feature names for later use
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(X.columns.tolist(), f)

# Save column names that were scaled
with open('scaled_columns.pkl', 'wb') as f:
    pickle.dump(cols_to_scale, f)

print("Model training completed successfully!")
print("Files saved:")
print("- life_expectancy_model.h5")
print("- country_encoder.pkl")
print("- status_encoder.pkl") 
print("- scaler.pkl")
print("- feature_names.pkl")
print("- scaled_columns.pkl")

# Display model summary
model.summary()

# Plot training history
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['mean_absolute_error'], label='Training MAE')
plt.plot(history.history['val_mean_absolute_error'], label='Validation MAE')
plt.title('Model MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()

plt.tight_layout()
plt.show()

# Display some predictions vs actual
print("\nSample Predictions vs Actual:")
for i in range(10):
    print(f"Predicted: {y_pred[i][0]:.2f}, Actual: {y_test.iloc[i]:.2f}")