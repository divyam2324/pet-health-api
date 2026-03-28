
from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Urgency mapping consistent with the notebook logic
URGENCY_MAP = {
    'Diabetes': 'Moderate - Schedule a vet visit',
    'Cancer': 'High - Consult a specialist',
    'PBFD': 'High - Isolation required',
    'Egg-Binding': 'Critical - Emergency visit needed'
}

# Load the trained model pipeline
with open('pet_health_model.pkl', 'rb') as f:
    model = pickle.load(f)
@app.route('/')
def home():
    return "Pet Health API is running!"
@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    symptoms = data.get('symptoms', '')

    if not symptoms:
        return jsonify({'error': 'No symptoms provided'}), 400

    # Make prediction
    prediction = model.predict([symptoms])[0]

    # Determine urgency
    urgency = URGENCY_MAP.get(prediction, 'Medium - Consult a veterinarian')

    return jsonify({
        'symptoms': symptoms,
        'disease': str(prediction),
        'urgency': urgency
    })

if __name__ == '__main__':
    app.run(port=5000)
