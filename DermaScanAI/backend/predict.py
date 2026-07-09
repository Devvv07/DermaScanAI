import os
import joblib
import numpy as np
from .utils import train_models_if_missing, get_paths

# Global variables for loaded models
_cnn_model = None
_best_model = None
_pca = None
_model_type = None  # 'cnn' or 'classical'

# Disease information dictionary matching class IDs (sorted alphabetically as in dermascanai.py)
# akiec=0, bcc=1, bkl=2, df=3, mel=4, nv=5, vasc=6
DISEASE_METADATA = {
    0: {
        "name": "Actinic Keratosis",
        "risk": "HIGH RISK",
        "recommendation": "Specialist consultation and biopsy are recommended as this lesion may be pre-cancerous or cancerous (Actinic Keratosis / Bowen's Disease)."
    },
    1: {
        "name": "Basal Cell Carcinoma",
        "risk": "HIGH RISK",
        "recommendation": "Basal Cell Carcinoma is a common form of skin cancer. Dermatologist consultation is recommended for diagnosis, staging, and surgical removal options."
    },
    2: {
        "name": "Benign Keratosis",
        "risk": "LOW RISK",
        "recommendation": "Benign keratosis-like lesion (solar lentigo, seborrheic keratosis). Routine clinical monitoring and standard periodic self-examination are recommended."
    },
    3: {
        "name": "Dermatofibroma",
        "risk": "LOW RISK",
        "recommendation": "Benign dermatofibroma lesion. No immediate action required. Monitor periodically for changes in size, shape, or color."
    },
    4: {
        "name": "Melanoma",
        "risk": "HIGH RISK",
        "recommendation": "Immediate specialist review required. This lesion exhibits high-confidence features associated with malignant melanoma. Consult a dermatologist urgently for a biopsy."
    },
    5: {
        "name": "Melanocytic Nevus",
        "risk": "LOW RISK",
        "recommendation": "Benign melanocytic nevus (common mole). No immediate action required. Regular self-examination (ABCDE rules) is advised."
    },
    6: {
        "name": "Vascular Lesion",
        "risk": "MEDIUM RISK",
        "recommendation": "Benign vascular skin lesion (cherry angioma, pyogenic granuloma). Standard clinical evaluation and periodic monitoring are recommended."
    }
}

def load_models():
    global _cnn_model, _best_model, _pca, _model_type
    
    # Check and trigger auto-training if model files are missing
    train_models_if_missing()
    
    backend_dir, _, _ = get_paths()
    cnn_path = os.path.join(backend_dir, 'cnn_model.h5')
    best_model_path = os.path.join(backend_dir, 'best_model.pkl')
    pca_path = os.path.join(backend_dir, 'pca.pkl')
    
    # Try loading CNN first
    if os.path.exists(cnn_path):
        try:
            print("Attempting to load CNN model...")
            import tensorflow as tf
            # Load Keras CNN model
            _cnn_model = tf.keras.models.load_model(cnn_path)
            _model_type = 'cnn'
            print("CNN model loaded successfully.")
            return
        except Exception as e:
            print(f"Failed to load CNN model: {e}. Falling back to classical model...")
            
    # Load Classical model + PCA
    if os.path.exists(best_model_path) and os.path.exists(pca_path):
        try:
            print("Loading classical ML model and PCA...")
            _best_model = joblib.load(best_model_path)
            _pca = joblib.load(pca_path)
            _model_type = 'classical'
            print("Classical ML model loaded successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to load classical models: {e}")
    else:
        raise FileNotFoundError("Trained model files not found even after checking.")

def predict_lesion(flat_array, cnn_array):
    """
    Predict skin lesion type using the loaded model.
    """
    global _cnn_model, _best_model, _pca, _model_type
    
    if _model_type is None:
        load_models()
        
    if _model_type == 'cnn' and _cnn_model is not None:
        # CNN prediction
        prob = _cnn_model.predict(cnn_array)[0]
    elif _model_type == 'classical' and _best_model is not None and _pca is not None:
        # PCA + Classical prediction
        pca_features = _pca.transform(flat_array)
        if hasattr(_best_model, "predict_proba"):
            prob = _best_model.predict_proba(pca_features)[0]
        else:
            class_id = int(_best_model.predict(pca_features)[0])
            prob = np.zeros(7)
            prob[class_id] = 1.0
    else:
        raise RuntimeError("No model is loaded for prediction.")
        
    class_id = int(np.argmax(prob))
    confidence = float(prob[class_id] * 100)
    
    # Get metadata
    meta = DISEASE_METADATA.get(class_id, {
        "name": "Unknown",
        "risk": "UNKNOWN",
        "recommendation": "No recommendation available."
    })
    
    return {
        "prediction": meta["name"],
        "confidence": confidence,
        "risk": meta["risk"],
        "recommendation": meta["recommendation"],
        "class_id": class_id
    }
