# This script uses the saved model to score a folder of new leaf photos
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # project folder (one level above scripts/)
sys.path.insert(0, str(ROOT))                   # so Python can find src/features.py

import joblib
import pandas as pd

from src.features import embed

# Folder to score: the one typed after the script name; if none is given, Common_Rust
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/Common_Rust"

paths = sorted(p for p in folder.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
model = joblib.load(ROOT / "outputs/model.joblib")

# One row per photo, with the probability of each class
scores = pd.DataFrame(model.predict_proba(embed(paths)), columns=model.classes_).round(3)
scores.insert(0, "image", [p.name for p in paths])
scores.to_csv(ROOT / "outputs/scores.csv", index=False)
print(scores.head())
