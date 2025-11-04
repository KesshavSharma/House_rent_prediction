from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        area_sqft = float(request.form['area_sqft'])
        distance_km = float(request.form['distance_km'])
        furnished = int(request.form['furnished'])
        bedrooms = int(request.form['bedrooms'])
        bathrooms = int(request.form['bathrooms'])
        
        # Prepare features for prediction
        features = np.array([[area_sqft, distance_km, furnished, bedrooms, bathrooms]])
        
        # Make prediction
        prediction = model.predict(features)
        
        return render_template('index.html', 
                             prediction_text=f'Predicted Monthly Rent: ₹{prediction[0]:,.2f}',
                             area_sqft=area_sqft,
                             distance_km=distance_km,
                             furnished=furnished,
                             bedrooms=bedrooms,
                             bathrooms=bathrooms)
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()
        
        area_sqft = float(data['area_sqft'])
        distance_km = float(data['distance_km'])
        furnished = int(data['furnished'])
        bedrooms = int(data['bedrooms'])
        bathrooms = int(data['bathrooms'])
        
        features = np.array([[area_sqft, distance_km, furnished, bedrooms, bathrooms]])
        prediction = model.predict(features)
        
        return jsonify({
            'predicted_rent': float(prediction[0]),
            'features': {
                'area_sqft': area_sqft,
                'distance_km': distance_km,
                'furnished': bool(furnished),
                'bedrooms': bedrooms,
                'bathrooms': bathrooms
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    print("Starting Flask server...")
    print("Open http://localhost:6969 in your browser")
    app.run(debug=True, host='0.0.0.0', port=6969)
