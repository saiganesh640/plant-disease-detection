
from pathlib import Path
import json
import io

import torch
import timm

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms


# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "best_model_weighted.pth"
CLASS_PATH = MODEL_DIR / "class_names_weighted.json"


# =====================================
# 2. DEVICE
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", DEVICE)


# =====================================
# 3. LOAD CLASS NAMES
# =====================================

with open(CLASS_PATH, "r") as f:
    classes = json.load(f)


# =====================================
# 4. LOAD TRAINED MODEL
# =====================================

model = timm.create_model(
    "efficientnet_b0",
    pretrained=False,
    num_classes=len(classes)
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

model.to(DEVICE)
model.eval()

print("Plant disease model loaded successfully!")


# =====================================
# 5. IMAGE TRANSFORMATION
# =====================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# =====================================
# 6. FASTAPI APPLICATION
# =====================================

app = FastAPI(
    title="Plant Disease Detection API",
    description="AI-powered plant disease prediction API",
    version="1.0.0"
)


# =====================================
# 7. CORS CONFIGURATION
# =====================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# =====================================
# 8. HOME ROUTE
# =====================================

@app.get("/")
def home():
    return {
        "message": "Plant Disease Detection API is running",
        "model": "EfficientNet-B0",
        "classes": len(classes)
    }


# =====================================
# 9. PREDICTION ROUTE
# =====================================

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    if file.content_type not in [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]:
        raise HTTPException(
            status_code=400,
            detail="Please upload a JPEG, PNG, or WebP image."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Image size must be under 10 MB."
        )

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted_index = probabilities.max(dim=1)

    predicted_label = classes[predicted_index.item()]

    # Separate plant and disease names
    parts = predicted_label.split("___", 1)

    plant_name = parts[0].replace("_", " ").title()
    disease_name = (
        parts[1].replace("_", " ").title()
        if len(parts) > 1 else "Unknown"
    )

    return {
        "success": True,
        "plant": plant_name,
        "disease": disease_name,
        "predicted_class": predicted_label,
        "confidence": round(confidence.item() * 100, 2)
    }
