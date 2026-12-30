"""Recognise one picture:  python predict.py my_photo.jpg"""
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

from src.feature_extraction import extract_hog_batch
from src.preprocessing import preprocess_batch

MODEL = Path(__file__).resolve().parent / "models" / "all_classes_svm.joblib"

if len(sys.argv) != 2:
    raise SystemExit("Usage: python predict.py my_photo.jpg")
if not MODEL.exists():
    raise SystemExit("Run train_all.py first.")
if not Path(sys.argv[1]).is_file():
    raise SystemExit("Picture not found.")

bgr = cv2.imdecode(np.fromfile(sys.argv[1], np.uint8), cv2.IMREAD_COLOR)
if bgr is None:
    raise SystemExit("Cannot read this picture. Use JPG or PNG.")

# cut the centre square, then shrink to the size used in training
h, w = bgr.shape[:2]
s = min(h, w)
top, left = (h - s) // 2, (w - s) // 2
small = cv2.resize(bgr[top:top + s, left:left + s], (32, 32), interpolation=cv2.INTER_AREA)
rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

data = joblib.load(MODEL)
x = extract_hog_batch(preprocess_batch(rgb[None])["blurred"])
scores = data["model"].decision_function(x)[0]
best = np.argsort(scores)[::-1][:3]

print("Answer:", data["classes"][best[0]])
print("Other guesses:", ", ".join(data["classes"][i] for i in best[1:]))