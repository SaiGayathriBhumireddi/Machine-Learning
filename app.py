from flask import Flask, request, jsonify
from flask_cors import CORS  # CORS for frontend-backend interaction
import pickle
import numpy as np

# Initialize Flask app and enable CORS
app = Flask(__name__)
CORS(app)

# Load models
with open('naive_bayes_model.pkl', 'rb') as f:
    naive_bayes_model = pickle.load(f)
with open('perceptron_model.pkl', 'rb') as f:
    perceptron_model = pickle.load(f)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    model_type = data.get('model_type', 'naive_bayes')
    input_features = np.array([[data['glucose'], data['insulin'], data['bmi'], data['age']]])

    # Choose model based on input
    if model_type == 'naive_bayes':
        prediction = naive_bayes_model.predict(input_features)
    elif model_type == 'perceptron':
        prediction = perceptron_model.predict(input_features)
    else:
        return jsonify({'error': 'Invalid model type'}), 400

    return jsonify({'diabetes_type': int(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)
