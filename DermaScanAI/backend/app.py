import os
import sys
from flask import Flask, request, jsonify
from flask_cors import CORS

# Add parent directory to path so relative imports work if app.py is executed directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.preprocess import preprocess_image
from backend.predict import predict_lesion, load_models

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Load models on startup
try:
    print("Pre-loading models at server startup...")
    load_models()
except Exception as e:
    print(f"Warning: Models could not be pre-loaded: {e}. They will be loaded/trained on the first request.")

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({
        "status": "running",
        "project": "DermaScan AI"
    })

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image field in form data"}), 400
        
    file = request.files['image']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400
        
    try:
        image_bytes = file.read()
        
        # Preprocess the image
        flat_array, cnn_array = preprocess_image(image_bytes)
        
        # Run prediction
        prediction_result = predict_lesion(flat_array, cnn_array)
        
        return jsonify(prediction_result)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    # Listen on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)
