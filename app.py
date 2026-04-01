from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the saved model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from the form
        area_sqft   = float(request.form['area_sqft'])
        bedrooms    = int(request.form['bedrooms'])
        bathrooms   = int(request.form['bathrooms'])
        age_years   = int(request.form['age_years'])
        distance_km = float(request.form['distance_km'])

        # Make prediction
        features = np.array([[area_sqft, bedrooms, bathrooms, age_years, distance_km]])
        prediction = model.predict(features)[0]

        # Format price nicely
        formatted_price = f"₹{prediction:,.0f}"

        return render_template('index.html',
                               prediction=formatted_price,
                               area=area_sqft,
                               bedrooms=bedrooms,
                               bathrooms=bathrooms,
                               age=age_years,
                               distance=distance_km)
    except Exception as e:
        return render_template('index.html', error=str(e))

if __name__ == '__main__':
    app.run(debug=True)