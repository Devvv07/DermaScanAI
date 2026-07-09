# 🌟 DermaScan AI: Integrated Clinical Skin Lesion Screening System

DermaScan AI is a clinical workspace web application that utilizes machine learning and digital image processing to screen for early signs of skin cancer. By analyzing user-uploaded dermatoscopic images of skin lesions, the system assists clinical professionals and dermatologists in evaluating the presence of seven distinct skin condition categories. It generates clinical recommendations, risk level estimations, and downloadable patient screening reports.

---

## 🚀 Features

- **Multi-Class Skin Classification**: Detects 7 clinical skin condition types using trained machine learning models.
- **Unified Clinical Workspace**: A cohesive dashboard interface featuring drag-and-drop file uploads, image previews, and real-time inference indicators.
- **Real-Time Confidence & Risk Analysis**: Displays classification confidence percentages alongside clear risk level notifications (HIGH, MEDIUM, or LOW risk).
- **Clinical Recommendation Generator**: Provides personalized medical suggestions tailored to the predicted lesion type.
- **Patient Logs Database**: Logs all past diagnostics on-device using browser `LocalStorage` with filter, search, and deletion tools.
- **PDF Report Generation**: Exports professional patient screening reports directly from results and log databases.
- **Automated Fallback Architecture**: Seamlessly falls back to classical SVM/PCA classification in environments lacking TensorFlow/CNN libraries.
- **Headless Auto-Training Sequence**: Detects missing model files on startup, runs training locally, and automatically copies generated binaries into the backend directory.

---

## 🛠️ Technology Stack

| Layer | Component | Details |
| --- | --- | --- |
| **Frontend** | HTML5 / JavaScript | Semantic elements, Tailwind CSS (via CDN), Vanilla JS, browser `LocalStorage` |
| **Backend** | Python / Flask | Web server API handling file uploads, preprocessing, and model inference |
| **Machine Learning**| Scikit-learn / Joblib | SVM RBF model, Principal Component Analysis (PCA) |
| **Deep Learning** | TensorFlow / Keras | CNN classifier (optional fallback/if trained) |
| **Image Processing**| Pillow (PIL) | RGB conversion, LANCZOS resizing, and normalization |

---

## 📁 Folder Structure

The actual project files are organized as follows:

```
DermaScanAi/
│
├── README.md                   # Project main documentation
├── training/                   # Model training components
│   └── dermascanai.py          # ML training and evaluation script
│
├── backend/                    # Python API backend
│   ├── app.py                  # Flask web application server
│   ├── predict.py              # Prediction routing and class recommendations
│   ├── preprocess.py           # Image resizing and normalization pipeline
│   ├── utils.py                # Headless auto-training utility
│   ├── requirements.txt        # Python dependency manifest
│   ├── README.md               # Backend documentation
│   ├── best_model.pkl          # Trained Support Vector Machine (SVM) model
│   └── pca.pkl                 # Trained Principal Component Analysis object
│
├── dataset/                    # Dataset directory
│   ├── dataset.py              # Raw path list resolver
│   ├── HAM10000_metadata.csv   # HAM10000 metadata CSV
│   ├── hmnist_28_28_L.csv      # Grayscale pre-extracted flat pixel CSV
│   └── hmnist_28_28_RGB.csv    # RGB pre-extracted flat pixel CSV
│
└── frontend/                   # Client workspace files
    ├── index.html              # Main workspace dashboard
    ├── about_project/
    │   └── code.html           # Research methodology documentation
    ├── dashboard/
    │   └── code.html           # Image choosing and prediction trigger
    ├── prediction_history/
    │   └── code.html           # Historical database view
    └── results/
        └── code.html           # Screen for details, confidence, and reports
```

---

## ⚙️ Installation & Setup

Ensure you have **Python 3.10+** installed on your system.

### **1. Backend Setup**
1. Open a terminal and navigate to the backend folder:
   ```bash
   cd backend
   ```
2. Install the necessary Python packages:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Flask server:
   ```bash
   python app.py
   ```
   *Note: If the required model files (`best_model.pkl` and `pca.pkl`) are missing, the server will automatically launch `training/dermascanai.py` to train them on your local machine using the dataset CSVs.*

### **2. Frontend Setup**
The frontend consists of static files and runs directly in the browser:
- Open `frontend/index.html` directly in your web browser.
- Alternatively, serve it using any lightweight static web server:
  ```bash
  python -m http.server 8000 --directory frontend
  ```
  Open your browser to [http://localhost:8000](http://localhost:8000).

---

## 🔌 API Endpoints

The Flask server listens on [http://localhost:5000](http://localhost:5000) by default.

### **GET /**
Verifies server health and running status.
* **Response (200 OK)**:
  ```json
  {
    "project": "DermaScan AI",
    "status": "running"
  }
  ```

### **POST /predict**
Uploads a skin lesion image for AI evaluation.
* **Content-Type**: `multipart/form-data`
* **Request Fields**:
  * `image`: Binary image file (JPEG, PNG, JPG)
* **Response (200 OK)**:
  ```json
  {
    "class_id": 4,
    "confidence": 95.3,
    "prediction": "Melanocytic nevi",
    "recommendation": "Regular self-examinations are advised. Report any changes in color, size, or shape to a clinical professional.",
    "risk": "LOW RISK"
  }
  ```

---

## 📊 Dataset Information

DermaScan AI utilizes the clinical **HAM10000 dataset** ("Human Against Machine with 10000 training images"). It acts as a diagnostic benchmark consisting of dermatoscopic images spanning 7 distinct lesion categories:

| Lesion Abbreviation | Full Disease Name | Clinical Risk Category |
| --- | --- | --- |
| **akiec** | Actinic keratoses and Intraepithelial Carcinoma | Medium Risk |
| **bcc** | Basal Cell Carcinoma | High Risk |
| **bkl** | Benign Keratosis-like Lesions | Low Risk |
| **df** | Dermatofibroma | Low Risk |
| **mel** | Melanoma | High Risk |
| **nv** | Melanocytic Nevi | Low Risk |
| **vasc** | Vascular Lesions | Low Risk |

---

## 🧠 Model Information

1. **Dimensionality Reduction**: Principal Component Analysis (PCA) reduces the $28 \times 28 \times 3$ input dimension ($2,352$ features) down to $100$ principal components to extract variance.
2. **Classifier**: A Support Vector Classifier (SVC) utilizing a Radial Basis Function (RBF) kernel is employed for final classification, achieving high class-balanced recall.
3. **CNN Fallback**: A 2D Convolutional Neural Network with max pooling and dropout layers is prepared to execute if TensorFlow is locally installed.

---

## 🔮 Future Enhancements

- **Mobile Integration**: Optimize layout scaling for tablets and phones used in outpatient clinics.
- **Multi-Image Patient Records**: Allow physicians to upload multiple sequential lesion scans for checking patient progress.
- **Secure Authentication**: Add clinician account verification and HIPAA-compliant database synchronization.

---

## 🤝 Contributing

Contributions to the codebase, layout, and machine learning components should follow clinical standard operating procedures. Pull requests must include passing test files for validation.

---

## 📄 License

This software is provided for screening and educational aid purposes only. It does NOT replace professional medical consult or biopsy. Check standard medical licensing agreements.

---

## 👥 Authors

Integrated by **Hitanshu, Ishani, and Dev** (© 2026).
