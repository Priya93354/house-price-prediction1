from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained pipeline model
model = joblib.load("california_best_xgb_pipeline.joblib")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Collect all 9 input values from the form
        input_data = {
            'longitude': float(request.form['longitude']),
            'latitude': float(request.form['latitude']),
            'housing_median_age': float(request.form['housing_median_age']),
            'total_rooms': float(request.form['total_rooms']),
            'total_bedrooms': float(request.form['total_bedrooms']),
            'population': float(request.form['population']),
            'households': float(request.form['households']),
            'median_income': float(request.form['median_income']),
            'ocean_proximity': request.form['ocean_proximity']
        }

        # Convert to DataFrame for model input
        df = pd.DataFrame([input_data])

        # Predict
        prediction = model.predict(df)[0]
        result = f"🏡 Predicted Median House Value: ${prediction:,.2f}"

        return render_template('index.html', prediction_text=result)

    except Exception as e:
        return render_template('index.html', prediction_text=f"⚠️ Error: {str(e)}")
    
if __name__ == "__main__":
    from waitress import serve
    import os
    port = int(os.environ.get("PORT", 8000))
    serve(app, host="0.0.0.0", port=port)

