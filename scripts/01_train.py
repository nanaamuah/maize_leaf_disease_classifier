# This script trains the leaf disease classifier and tests it
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # project folder (one level above scripts/)
sys.path.insert(0, str(ROOT))                   # so that Python can find src/features.py

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import embed, list_images

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# This syntax reads every photo and describes it with 960 numbers
paths, y = list_images(ROOT / "data/raw")
X = embed(paths)

# 80% of the photos to train and 20% to test, with the same disease mix in both
train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=42)

# Logistic regression on the 960 numbers
# class_weight="balanced" because Gray Leaf Spot has about half as many photos as the others
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
model.fit(X[train], y[train])
pred = model.predict(X[test])
print(classification_report(y[test], pred, digits=3))

# Confusion matrix: each row shows where the photos of one disease ended up
ConfusionMatrixDisplay.from_predictions(y[test], pred, normalize="true", xticks_rotation=45)
plt.tight_layout()
plt.savefig(OUT / "confusion_matrix.png", dpi=200)

# Colour test: scores the same test photos again in black and white
# A big drop in F1 means the model leans heavily on colour
X_gray = embed([paths[i] for i in test], gray=True)
print("F1 colour:", round(f1_score(y[test], pred, average="macro"), 3))
print("F1 grey:  ", round(f1_score(y[test], model.predict(X_gray), average="macro"), 3))

joblib.dump(model, OUT / "model.joblib")
