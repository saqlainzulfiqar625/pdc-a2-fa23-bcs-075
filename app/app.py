"""Food-101 classifier web app (FA23-BCS-075).

GET  /accuracy -> values from metrics.json written by the Kaggle training run
POST /predict  -> multipart field "image" -> {"label": ..., "confidence": ...}
"""
import io
import json
import os

import timm
import torch
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import transforms as T

MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(os.path.dirname(__file__), "..", "model"))
torch.set_num_threads(max(1, os.cpu_count() or 1))

ckpt = torch.load(os.path.join(MODEL_DIR, "model.pt"), map_location="cpu", weights_only=False)
CLASSES = ckpt["classes"]
model = timm.create_model(ckpt["arch"], pretrained=False, num_classes=len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()
with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
    METRICS = json.load(f)

# exactly the evaluation preprocessing used in kaggle/train.py
PREP = T.Compose([T.Resize(ckpt["resize"]), T.CenterCrop(ckpt["img_size"]), T.PILToTensor()])
MEAN = torch.tensor(ckpt["mean"]).view(1, 3, 1, 1) * 255
STD = torch.tensor(ckpt["std"]).view(1, 3, 1, 1) * 255

app = Flask(__name__)


@app.get("/")
def index():
    return jsonify({"service": "food101-classifier", "student_id": METRICS["student_id"],
                    "endpoints": ["GET /accuracy", "POST /predict (multipart field 'image')"]})


@app.get("/accuracy")
def accuracy():
    keys = ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id")
    return jsonify({k: METRICS[k] for k in keys})


@app.post("/predict")
def predict():
    f = request.files.get("image")
    if f is None:
        return jsonify({"error": "send the picture as multipart field 'image'"}), 400
    try:
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
    except Exception:
        return jsonify({"error": "could not read the image"}), 400
    x = (PREP(img).unsqueeze(0).float() - MEAN) / STD
    with torch.inference_mode():
        prob = model(x).softmax(1)[0]
    conf, idx = prob.max(0)
    return jsonify({"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
