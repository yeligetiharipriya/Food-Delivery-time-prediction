from flask import Flask, request, render_template
import pickle
import numpy as np


app = Flask(__name__)

with open('rf_model_optimized.pkl', 'rb') as f:
    rf_model = pickle.load(f)
with open('xgb_model_optimized.pkl', 'rb') as f:
    xgb_model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    age = int(request.form['age'])
    rating = float(request.form['rating'])
    distance = float(request.form['distance'])
    delay = float(request.form['delay'])
    vehicle_condition = int(request.form['vehicle_condition'])
    order_hour = int(request.form['order_hour'])
    order_day_of_week = int(request.form['order_day_of_week'])

    input_data = np.array([[age, rating, distance, delay, vehicle_condition, order_hour, order_day_of_week]])

    input_data_scaled = scaler.transform(input_data)

    
    rf_prediction = rf_model.predict(input_data_scaled)[0]
    xgb_prediction = xgb_model.predict(input_data_scaled)[0]

    return render_template(
        'result.html',
        age=age,
        rating=rating,
        distance=distance,
        delay=delay,
        vehicle_condition=vehicle_condition,
        order_hour=order_hour,
        order_day_of_week=order_day_of_week,
        rf_result=f"{rf_prediction:.2f} mins",
        xgb_result=f"{xgb_prediction:.2f} mins"
    )

if __name__ == '__main__':
    app.run(debug=True)
