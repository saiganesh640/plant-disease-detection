#  Plant Disease Detection System

An AI-powered web application that identifies plant diseases from leaf images using Deep Learning. The system uses an EfficientNet-B0 model and provides predictions through a React frontend and FastAPI backend.

##  Project Overview

The Plant Disease Detection System analyzes uploaded leaf images and predicts the corresponding plant disease or healthy condition.

### Key Features
- Upload plant leaf images.
- Identify plant and disease categories.
- Predict healthy or diseased conditions.
- Display prediction confidence.
- Access predictions through a web interface.

## Machine Learning Model

- **Architecture:** EfficientNet-B0
- **Approach:** Transfer Learning
- **Framework:** PyTorch
- **Image Input Size:** 224 × 224
- **Number of Classes:** 34
- **Plant Types:** 11
- **Training Images:** 3,850
- **Validation Images:** 825
- **Test Images:** 825

### Model Performance

| Metric | Weighted Model |
|---|---:|
| Test Accuracy | 98.91% |
| Precision (Macro) | 98% |
| Recall (Macro) | 98% |
| F1-Score (Macro) | 98% |

*Results are from the project's held-out test split. The test results were also used to compare model versions, so independent external validation is still recommended.*

## Project Structure

```text
plant-disease-detection/
│
├── backend/
│   └── main.py
│
├── data/
│   └── processed/
│       ├── train.csv
│       ├── validation.csv
│       └── test.csv
│
├── models/
│   ├── best_model_weighted.pth
│   └── class_names_weighted.json
│
├── src/
│   ├── inspect_dataset.py
│   ├── preprocess.py
│   ├── check_class_balance.py
│   ├── check_leakage.py
│   ├── train.py
│   ├── evaluate.py
│   ├── evaluate_weighted.py
│   ├── analyze_errors.py
│   └── visualize_errors.py
│
├── frontend/
│   ├── public/
│   └── src/
│       ├── assets/
│       ├── App.jsx
│       ├── App.css
│       ├── index.css
│       └── main.jsx
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🛠️ Technologies Used

**Machine Learning & Deep Learning**
- Python
- PyTorch
- EfficientNet-B0
- Torchvision
- timm
- Scikit-learn

**Backend**
- FastAPI
- Uvicorn
- Python

**Frontend**
- React.js
- JavaScript
- HTML
- CSS
- Vite

**Data Processing**
- NumPy
- Pandas
- Pillow
- Matplotlib

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/saiganesh640/plant-disease-detection.git
cd plant-disease-detection
```

### 2. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

For GPU acceleration, install a PyTorch build compatible with your NVIDIA GPU and CUDA environment.

### 4. Start the backend

Run from the project root:

```powershell
python -m uvicorn backend.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Start the frontend

Open another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend:

`http://localhost:5173`

## Dataset

The project uses a dataset containing:
- 5,500 leaf images.
- 34 disease and healthy-condition classes.
- 11 plant types.
- Stratified training, validation and test splits.

The original dataset is not included in this public repository. Obtain the authorized dataset separately and configure the CSV image paths before training.

## Model Workflow

1. Dataset inspection and validation.
2. Image preprocessing and augmentation.
3. Training using EfficientNet-B0 transfer learning.
4. Validation and model selection.
5. Model evaluation and error analysis.
6. Saving the trained model.
7. Loading the model through FastAPI.
8. Sending images from React to the backend.
9. Displaying the prediction and confidence.

## Future Improvements

- Improve classification of visually similar diseases.
- Evaluate the model on independent real-world images.
- Add explainable AI using Grad-CAM.
- Improve class imbalance handling.
- Deploy the application to a cloud platform.

## Project Status

**Development and model integration in progress.**

This project combines Deep Learning, computer vision, REST API development and frontend engineering to build an end-to-end plant disease detection application.
