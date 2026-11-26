"""FastAPI demo for the Food Image Classifier (MobileNetV2, 10 Food-101 classes).

Run:
    pip install -r requirements.txt
    uvicorn app:app --reload
Then open http://127.0.0.1:8000/docs and try POST /predict with an image.

Needs model_best.pth and class_names.json (from the notebook's outputs/ folder)
in the same directory as this file.
"""
import io
import json
from pathlib import Path

import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

BASE = Path(__file__).parent
CLASSES = json.loads((BASE / "class_names.json").read_text())

# Same architecture as training: MobileNetV2 with a new 10-class head
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
model.load_state_dict(torch.load(BASE / "model_best.pth", map_location="cpu"))
model.eval()

# Must match the notebook's eval transform exactly
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="Food Image Classifier")


@app.get("/")
def root():
    return {"status": "ok", "classes": CLASSES}


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 3):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="File is not a valid image.")

    with torch.no_grad():
        probs = torch.softmax(model(preprocess(img).unsqueeze(0)), dim=1)[0]

    top = torch.topk(probs, k=min(top_k, len(CLASSES)))
    return {
        "prediction": CLASSES[top.indices[0]],
        "top_k": [
            {"class": CLASSES[i], "confidence": round(float(p), 4)}
            for p, i in zip(top.values, top.indices)
        ],
    }
