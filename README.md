# Maize leaf disease classifier

In this project, I sorted maize leaf photos into four classes: Blight, Common Rust, Gray Leaf Spot and Healthy. Essentially, the project tests whether a pre-trained image network, with a simple classifier on top, can separate the main foliar diseases of maize without training a deep network from scratch. A short report is in `report.qmd` ([view the rendered report](https://nanaamuah.github.io/maize_leaf_disease_classifier/report.html)).

## Data

Corn or Maize Leaf Disease Dataset (Kaggle): https://www.kaggle.com/datasets/smaranjitghose/corn-or-maize-leaf-disease-dataset

The dataset has 4,188 photos: Blight 1,146; Common Rust 1,306; Gray Leaf Spot 574; Healthy 1,162. The zipped file need to be Unzipped such that each class is a folder inside `data/raw/`. The photos were not included in this repository because of the large folder size.

## Folders

```
src/features.py            turns each photo into 960 numbers (MobileNetV3)
scripts/01_train.py        trains and tests the classifier, runs the colour test
scripts/02_score_folder.py scores a folder of new photos with the saved model
outputs/                   confusion_matrix.png, model.joblib, scores.csv
```

## How to run

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/01_train.py
python scripts/02_score_folder.py data/raw/Common_Rust
```

## Results

Healthy leaves were all classified correctly, followed by Common Rust (95%), Blight (92%) and Gray Leaf Spot (86%). Most errors were between Blight and Gray Leaf Spot, however, the overall accuracy was 94.4% and macro F1 was 0.930. On the same photos in black and white, macro F1 fell to 0.714; Common Rust was still recognised, but healthy leaves and Gray Leaf Spot were not, so the model relies partly on colour.

## Limitations

The photos come from one public dataset and are mostly single leaves with clean backgrounds. However, in real life, the accuracy on photos taken from farmers' fields may likely be lower.

## AI use

I used Claude (Opus 5.5) to help write the README and report in a structured way, and Github Copilot to debug the scripts in Positron.

![Visitor Count](https://api.visitorbadge.io/api/visitors?path=nanaamuah/maize_leaf_disease_classifier&countColor=%23263759)
