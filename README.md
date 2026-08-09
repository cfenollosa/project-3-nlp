# Fake News Detection Using NLP

Binary news headline classifier using **TF-IDF + Logistic Regression**.

## Objective
Train a model to classify headlines with the labels used in this project:
- `0` = **fake**
- `1` = **real**

## Current Structure

```
.
├── dataset/
│   ├── training_data.csv
│   └── testing_data.csv
├── scripts/
│   ├── train.py
│   └── predict.py
├── src/
│   └── fake_news/
│       ├── __init__.py
│       └── pipeline.py
├── tests/
│   └── test_pipeline.py
├── NLP_Fake_News_Project.ipynb
├── requirements.txt
└── README.md
```

## Local Setup

```bash
cd <project-directory>
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## Training

```bash
PYTHONPATH=src python scripts/train.py \
  --train-data dataset/training_data.csv \
  --model-out models/logistic_regression.joblib \
  --vectorizer-out models/tfidf_vectorizer.joblib
```

The script:
1. splits the data into train/validation sets;
2. prints validation metrics (accuracy/precision/recall/f1);
3. retrains on the full dataset;
4. saves the model and vectorizer to `models/`.

## Prediction

```bash
PYTHONPATH=src python scripts/predict.py \
  --test-data dataset/testing_data.csv \
  --model models/logistic_regression.joblib \
  --vectorizer models/tfidf_vectorizer.joblib \
  --output testing_predicted.csv
```

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py' -v
```

## Notebook

`NLP_Fake_News_Project.ipynb` remains in the repository for exploration and analytical history.
Reproducible training/prediction is now handled by the scripts in `scripts/`.
