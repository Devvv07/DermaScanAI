# DermaScan AI - Backend API

This is the Flask backend server for the DermaScan AI Skin Cancer Detection application. It serves image preprocessing and prediction requests.

## Folder Structure

```
backend/
├── app.py              # Main Flask server entrypoint
├── predict.py          # Lesion classification prediction logic
├── preprocess.py       # Image resizing and normalization pipeline
├── utils.py            # Headless training auto-execution utility
└── requirements.txt    # Python dependencies list
```

## API Endpoints

### 1. Health Check
* **URL**: `/`
* **Method**: `GET`
* **Response**:
  ```json
  {
    "status": "running",
    "project": "DermaScan AI"
  }
  ```

### 2. Predict Lesion
* **URL**: `/predict`
* **Method**: `POST`
* **Content-Type**: `multipart/form-data`
* **Body Fields**:
  * `image`: Binary image file (JPEG, PNG, etc.)
* **Success Response (200 OK)**:
  ```json
  {
    "prediction": "Melanoma",
    "confidence": 95.3,
    "risk": "HIGH RISK",
    "recommendation": "Immediate specialist review required...",
    "class_id": 4
  }
  ```
* **Error Response (400/500)**:
  ```json
  {
    "error": "Error message description"
  }
  ```

## How to Run

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the Flask server:
   ```bash
   python app.py
   ```
   The server will start on `http://localhost:5000/`.
