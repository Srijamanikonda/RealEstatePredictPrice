

# from flask import Flask, render_template, request
# import joblib
# import numpy as np
# import os

# app = Flask(__name__, template_folder='../templates', static_folder='../templates/static')

# # --- Model Loading ---
# # MODEL_PATH = 'model/best_hyderabad_model_with_location.pkl'
# MODEL_PATH = 'model/best_hyderabad_linear_model.pkl'
# COLUMNS_PATH = 'model/hyderabad_column_names.pkl'

# try:
#     model = joblib.load(MODEL_PATH)
#     feature_columns = joblib.load(COLUMNS_PATH)
#     # Extract location names from the full column list
#     location_list = sorted([col.replace('loc_', '') for col in feature_columns if col.startswith('loc_')])
#     print("✅ Hyderabad Model and columns loaded successfully.")
# except Exception as e:
#     model = None
#     feature_columns = []
#     location_list = []
#     print(f"❌ ERROR: Model or columns file not found. Run ml_pipeline.py first. Error: {e}")


# @app.route('/', methods=['GET', 'POST'])
# def predict():
    
#     prediction_text = None
    
#     if request.method == 'POST':
#         if model is None:
#             prediction_text = "ERROR: ML Model is not available."
#             return render_template('home.html', prediction_text=prediction_text, location_list=location_list)
            
#         try:
#             # 1. Get inputs from the form (New 'location' input included)
#             sqft = float(request.form['area'])
#             bhk = float(request.form['bedroom'])
#             bath = float(request.form['bathroom'])
#             furnish = float(request.form['furnish'])
#             location = request.form['location']
            
#             # 2. Create the input array based on the saved column order
#             X = np.zeros(len(feature_columns))
            
#             # Base features (must align with FEATURE_NAMES in ml_pipeline.py: area, Bedrooms, Bathrooms, Furnished_status)
#             X[0] = sqft      
#             X[1] = bhk       
#             X[2] = bath       
#             X[3] = furnish   
            
#             # 3. Apply One-Hot Encoding for the selected location
#             # Find the index of the selected location column
#             loc_column_name = 'loc_' + location
#             try:
#                 loc_index = feature_columns.index(loc_column_name)
#                 X[loc_index] = 1
#             except ValueError:
#                 # If location is rare and grouped into 'other', find 'loc_other'
#                 try:
#                     other_index = feature_columns.index('loc_other')
#                     X[other_index] = 1
#                 except ValueError:
#                     print("Warning: Location column not found in model features.")
            
#             # 4. Make prediction and format output
#             predicted_value = model.predict(X.reshape(1, -1))[0]
#             predicted_price_lakhs = predicted_value / 100000.0 
            
#             prediction_text = f"Predicted Price in {location}: ₹{predicted_price_lakhs:,.2f} Lakhs"
            
#         except Exception as e:
#             prediction_text = f"An unexpected error occurred: {e}"

#     return render_template('home.html', prediction_text=prediction_text, location_list=location_list)

# if __name__ == "__main__":
#     app.run(debug=True)



# from flask import Flask, render_template, request
# import joblib
# import numpy as np
# import os

# app = Flask(__name__, template_folder='../templates', static_folder='../templates/static')

# # --- Model Loading ---
# # MODEL_PATH = 'model/best_hyderabad_model_with_location.pkl'
# MODEL_PATH = 'model/best_hyderabad_linear_model.pkl'
# COLUMNS_PATH = 'model/hyderabad_column_names.pkl'

# try:
#     model = joblib.load(MODEL_PATH)
#     feature_columns = joblib.load(COLUMNS_PATH)
#     location_list = sorted([col.replace('loc_', '') for col in feature_columns if col.startswith('loc_')])
#     print("✅ Hyderabad Model and columns loaded successfully.")
# except Exception as e:
#     model = None
#     feature_columns = []
#     location_list = []
#     print(f"❌ ERROR: Model or columns file not found. Run ml_pipeline.py first. Error: {e}")


# def calculate_regional_average(model, feature_columns, location):
#     """Calculates the predicted average price for a standard property in a given location."""
    
#     # 1. Define the standardized property parameters (Average/Benchmark property)
#     BENCHMARK_SQFT = 1000.0
#     BENCHMARK_BHK = 2.0
#     BENCHMARK_BATH = 2.0
#     BENCHMARK_FURNISH = 1.0 # Unfurnished
    
#     # 2. Initialize input array
#     X_avg = np.zeros(len(feature_columns))
    
#     # 3. Map base features (index 0 to 3)
#     X_avg[0] = BENCHMARK_SQFT      
#     X_avg[1] = BENCHMARK_BHK       
#     X_avg[2] = BENCHMARK_BATH       
#     X_avg[3] = BENCHMARK_FURNISH   
    
#     # 4. Apply One-Hot Encoding for the location
#     loc_column_name = 'loc_' + location
    
#     if loc_column_name in feature_columns:
#         loc_index = feature_columns.index(loc_column_name)
#         X_avg[loc_index] = 1
#     elif 'loc_other' in feature_columns:
#         other_index = feature_columns.index('loc_other')
#         X_avg[other_index] = 1
    
#     # 5. Make the prediction
#     predicted_value = model.predict(X_avg.reshape(1, -1))[0]
#     predicted_price_lakhs = predicted_value / 100000.0 
    
#     return predicted_price_lakhs


# @app.route('/', methods=['GET', 'POST'])
# def predict():
    
#     prediction_text = None
#     average_price_text = None
    
#     if request.method == 'POST':
#         if model is None:
#             prediction_text = "ERROR: ML Model is not available."
#             return render_template('home.html', prediction_text=prediction_text, location_list=location_list)
            
#         try:
#             # 1. Get inputs from the form 
#             sqft = float(request.form['area'])
#             bhk = float(request.form['bedroom'])
#             bath = float(request.form['bathroom'])
#             furnish = float(request.form['furnish'])
#             location = request.form['location']
            
#             # --- Personal Property Prediction ---
#             X = np.zeros(len(feature_columns))
#             X[0] = sqft      
#             X[1] = bhk       
#             X[2] = bath       
#             X[3] = furnish   
            
#             loc_column_name = 'loc_' + location
#             if loc_column_name in feature_columns:
#                 loc_index = feature_columns.index(loc_column_name)
#                 X[loc_index] = 1
#             elif 'loc_other' in feature_columns:
#                 other_index = feature_columns.index('loc_other')
#                 X[other_index] = 1
            
#             predicted_value = model.predict(X.reshape(1, -1))[0]
#             predicted_price_lakhs = predicted_value / 100000.0 
            
#             prediction_text = f"Your Property Estimated Price: ₹{predicted_price_lakhs:,.2f} Lakhs"
            
#             # --- Regional Average Price Calculation ---
#             avg_lakhs = calculate_regional_average(model, feature_columns, location)
#             average_price_text = f"Benchmark Price (2 BHK, 1000 Sq Ft) in {location}: ₹{avg_lakhs:,.2f} Lakhs"
            
#         except Exception as e:
#             prediction_text = f"An unexpected error occurred: {e}"
#             average_price_text = None

#     return render_template('home.html', 
#                            prediction_text=prediction_text, 
#                            average_price_text=average_price_text,
#                            location_list=location_list)

# if __name__ == "__main__":
#     app.run(debug=True)

from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__, template_folder='../templates', static_folder='../templates/static')

# --- Model Loading ---
MODEL_PATH = 'model/best_hyderabad_linear_model.pkl'
COLUMNS_PATH = 'model/hyderabad_column_names.pkl'

try:
    model = joblib.load(MODEL_PATH)
    feature_columns = joblib.load(COLUMNS_PATH)
    # Extract location names for the dropdown menu
    location_list = sorted([col.replace('loc_', '') for col in feature_columns if col.startswith('loc_')])
    print("✅ Hyderabad Model and columns loaded successfully.")
except Exception as e:
    model = None
    feature_columns = []
    location_list = []
    print(f"❌ ERROR: Model or columns file not found. Run ml_pipeline.py first. Error: {e}")


@app.route('/', methods=['GET', 'POST'])
def predict():
    
    prediction_text = None
    
    if request.method == 'POST':
        if model is None:
            prediction_text = "ERROR: ML Model is not available."
            return render_template('home.html', prediction_text=prediction_text, location_list=location_list)
            
        try:
            # 1. Get inputs from the form 
            sqft = float(request.form['area'])
            bhk = float(request.form['bedroom'])
            bath = float(request.form['bathroom'])
            furnish = float(request.form['furnish'])
            location = request.form['location']
            
            # 2. Create the input array based on the saved column order
            X = np.zeros(len(feature_columns))
            
            # Map base features (index 0 to 3)
            X[0] = sqft      
            X[1] = bhk       
            X[2] = bath       
            X[3] = furnish   
            
            # 3. Apply One-Hot Encoding for the selected location
            loc_column_name = 'loc_' + location
            
            if loc_column_name in feature_columns:
                loc_index = feature_columns.index(loc_column_name)
                X[loc_index] = 1
            elif 'loc_other' in feature_columns:
                # Fallback to 'other' if the specific location was grouped
                other_index = feature_columns.index('loc_other')
                X[other_index] = 1
            
            # 4. Make prediction and format output
            predicted_value = model.predict(X.reshape(1, -1))[0]
            predicted_price_lakhs = predicted_value / 100000.0 
            
            # Only return the single property estimate
            prediction_text = f"Your Estimated Price in {location}: ₹{predicted_price_lakhs:,.2f} Lakhs"
            
        except Exception as e:
            prediction_text = f"An unexpected error occurred: {e}"

    return render_template('home.html', 
                           prediction_text=prediction_text, 
                           location_list=location_list)

if __name__ == "__main__":
    app.run(debug=True)