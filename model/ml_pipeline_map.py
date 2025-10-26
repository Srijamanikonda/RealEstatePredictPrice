import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import numpy as np
import joblib
import warnings

# Suppress SettingWithCopyWarning
pd.options.mode.chained_assignment = None
warnings.filterwarnings('ignore')

# --- Configuration ---
DATA_FILE = 'data/Hyderabad_House_Price.csv'
CLEANED_MAP_DATA_FILE = 'data/hyderabad_map_cleaned.csv'
MIN_LOCATIONS = 10 

# --- Model Training (Used primarily to get predictions for map markers) ---
def random_forest_regressor(X_train, X_test, y_train, y_test):
    model = RandomForestRegressor(n_estimators=10, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    return model

# --- Data Loading and Cleaning ---
try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    print(f"ERROR: Please ensure '{DATA_FILE}' is in the 'data' folder.")
    exit()

# 1. FIX PRICE AND AREA COLUMNS (Standard cleaning)
df['price'] = df['price(L)'] * 100000 
df['area'] = df['area_insqft'].astype(float) # Creates the 'area' column expected by the map script

# 2. Location Cleaning (Grouping rare locations)
location_counts = df['location'].value_counts()
rare_locations = location_counts[location_counts < MIN_LOCATIONS].index
df['location'] = df['location'].apply(lambda x: 'other' if x in rare_locations else x)

# 3. Create Placeholder/Required Features (For model training)
df['Bedrooms'] = 2 
df['Bathrooms'] = 2
df['Furnished_status'] = 1

# --- GEOCDING SIMULATION (MANDATORY FOR MAP) ---
LAT_CENTER = 17.3850
LON_CENTER = 78.4867
np.random.seed(42)

# Simulate Lat/Lon with small random spread for visualization
df['lat'] = LAT_CENTER + (np.random.rand(len(df)) - 0.5) * 0.05
df['lon'] = LON_CENTER + (np.random.rand(len(df)) - 0.5) * 0.05

# 4. Train a simple model (to get prediction prices for the map markers)
target = df['price']
FEATURE_NAMES = ['area', 'Bedrooms', 'Bathrooms', 'Furnished_status']
features = df[FEATURE_NAMES] 
X_train, X_test, y_train, y_test = train_test_split(features, target, test_size=0.2, random_state=80)
model = random_forest_regressor(X_train, X_test, y_train, y_test)

# 5. Get predictions for ALL rows
df['predicted_price'] = model.predict(df[FEATURE_NAMES])

# 6. Save the final map data (FIX: Ensure 'area' column is included here)
df[['location', 'area', 'lat', 'lon', 'price', 'predicted_price']].to_csv(CLEANED_MAP_DATA_FILE, index=False)

print(f"✅ Map Data created at {CLEANED_MAP_DATA_FILE}")
print("Ready to run map analysis via 'python server/main_map_analysis.py'")