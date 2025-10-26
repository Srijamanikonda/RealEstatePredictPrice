

# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.linear_model import LinearRegression
# from sklearn.metrics import r2_score
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.model_selection import GridSearchCV
# from sklearn.svm import SVR
# import numpy as np
# import joblib

# # --- Configuration ---
# MODEL_PATH = 'model/best_hyderabad_model_with_location.pkl'
# COLUMNS_PATH = 'model/hyderabad_column_names.pkl'
# DATA_FILE = 'data/Hyderabad_House_Price.csv'
# MIN_LOCATIONS = 10 # Locations with fewer than 10 data points will be grouped as 'other'

# # --- Data Loading and Cleaning ---

# try:
#     # Load the raw Hyderabad file
#     df = pd.read_csv(DATA_FILE)
# except FileNotFoundError:
#     print(f"ERROR: Please ensure '{DATA_FILE}' is in the 'data' folder.")
#     exit()

# # 1. FIX PRICE AND AREA COLUMNS (Resolves previous KeyErrors)
# df['price'] = df['price(L)'] * 100000 
# df['area'] = df['area_insqft'].astype(float) 

# # 2. Location Cleaning (Dimensionality Reduction: Group rare locations)
# # The raw column is 'location'
# location_counts = df['location'].value_counts()
# rare_locations = location_counts[location_counts < MIN_LOCATIONS].index
# df['location'] = df['location'].apply(lambda x: 'other' if x in rare_locations else x)

# # 3. Handle categorical data: One-Hot Encoding for 'location'
# df_encoded = pd.get_dummies(df, columns=['location'], prefix='loc')

# # 4. Create Placeholder Columns (If not present in raw data)
# # NOTE: Your raw CSV is missing Bedrooms, Bathrooms, Furnished_status, so we create them.
# df_encoded['Bedrooms'] = 2 
# df_encoded['Bathrooms'] = 2
# df_encoded['Furnished_status'] = 1

# # 5. Final Feature Selection
# features_to_keep = ['area', 'Bedrooms', 'Bathrooms', 'Furnished_status']
# location_features = [col for col in df_encoded.columns if col.startswith('loc_')]
# all_features = features_to_keep + location_features

# # Final Dataset preparation
# target = df_encoded['price']
# features = df_encoded[all_features] 

# # Save the column list for use in the Flask app (CRITICAL for prediction)
# joblib.dump(features.columns.tolist(), COLUMNS_PATH)

# X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=80)

# # --- Model Training (Random Forest) ---

# def random_forest_regressor(X_train, X_test, y_train, y_test):
#     # Use simpler parameters for speed, while maintaining good performance
#     model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
#     model.fit(X_train, y_train)
#     y_pred = model.predict(X_test)
#     mse = r2_score(y_test, y_pred)
#     return mse, model

# # --- Main Execution Block ---

# if __name__ == "__main__":
    
#     print("--- Starting Model Training for Hyderabad (With Location) ---")
    
#     rf_r2, rf_model = random_forest_regressor(X_train, X_test, y_train, y_test)
    
#     print(f"Random Forest R2 Score: {rf_r2:.4f}")
    
#     # Save the final trained model object
#     rf_model.fit(features, target)
#     joblib.dump(rf_model, MODEL_PATH)
    
#     print(f"✅ Final Model saved to {MODEL_PATH}")
#     print(f"✅ Column names saved to {COLUMNS_PATH}")
#     print("\nRun 'python server/main.py' to start the web app.")


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVR
import numpy as np
import joblib

# --- Configuration ---
# NOTE: Renamed model file to reflect the change to Linear Regression
MODEL_PATH = 'model/best_hyderabad_linear_model.pkl'
COLUMNS_PATH = 'model/hyderabad_column_names.pkl'
DATA_FILE = 'data/Hyderabad_House_Price.csv'
MIN_LOCATIONS = 10 

# --- Data Loading and Cleaning ---

try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print(f"ERROR: Please ensure '{DATA_FILE}' is in the 'data' folder.")
    exit()

# FIX: Rename, Calculate, and Create Features from Raw Data (Resolves all KeyErrors)
df['price'] = df['price(L)'] * 100000 
df['area'] = df['area_insqft'].astype(float) 

# Location Cleaning (Dimensionality Reduction: Group rare locations)
location_counts = df['location'].value_counts()
rare_locations = location_counts[location_counts < MIN_LOCATIONS].index
df['location'] = df['location'].apply(lambda x: 'other' if x in rare_locations else x)

# Handle categorical data: One-Hot Encoding for 'location'
df_encoded = pd.get_dummies(df, columns=['location'], prefix='loc')

# Create Placeholder Columns (Required by the Flask app input form)
df_encoded['Bedrooms'] = 2 
df_encoded['Bathrooms'] = 2
df_encoded['Furnished_status'] = 1

# Final Feature Selection
features_to_keep = ['area', 'Bedrooms', 'Bathrooms', 'Furnished_status']
location_features = [col for col in df_encoded.columns if col.startswith('loc_')]
all_features = features_to_keep + location_features

target = df_encoded['price']
features = df_encoded[all_features] 

# Save the column list for use in the Flask app (CRITICAL for prediction)
joblib.dump(features.columns.tolist(), COLUMNS_PATH)

X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=80)

# --- Model Functions (All models are defined for comparison/selection) ---

def linear_regression(X_train, X_test, y_train, y_test):
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = r2_score(y_test, y_pred)
    return mse, model

def random_forest_regressor(X_train, X_test, y_train, y_test):
    model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = r2_score(y_test, y_pred)
    return mse, model

# ... (You would include Decision Tree and SVR here if you run the comparison) ...

# --- Main Execution Block: TRAIN AND SAVE LINEAR REGRESSION ---

if __name__ == "__main__":
    
    print("--- Starting Model Training for Hyderabad: LINEAR REGRESSION ---")
    
    # 1. Train the Linear Regression Model
    lr_r2, lr_model = linear_regression(X_train, X_test, y_train, y_test)
    
    print(f"Linear Regression R2 Score: {lr_r2:.4f}")
    
    # 2. Save the final trained model object (fitted on ALL data)
    lr_model.fit(features, target)
    joblib.dump(lr_model, MODEL_PATH)
    
    print(f"✅ Final Model saved to {MODEL_PATH}")
    print("\nRun 'python server/main.py' to start the web app.")


