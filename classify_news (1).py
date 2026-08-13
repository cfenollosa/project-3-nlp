"""
Fake vs Real News Headline Classifier
=======================================

Goal:
  - Train a text classifier on `training_data.csv` (label 0 = fake, 1 = real)
  - Predict labels for `testing_data.csv` (currently all marked as 2 = unknown)
  - Write predictions to a new CSV, respecting the original file format
    (tab-separated, no header, no extra columns).

Approach:
  - TF-IDF vectorization of the headline text (word unigrams + bigrams,
    English stopwords removed, sublinear term-frequency scaling).
  - Logistic Regression classifier (fast, strong baseline for high-dimensional
    sparse text features like TF-IDF, and gives well-calibrated probabilities).
  - Model selection / hyperparameter tuning done via 5-fold cross-validation
    on the training set.
  - Final accuracy estimate obtained from a held-out validation split (20%
    of the training data, stratified) that the model never trains on.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
# Files are tab-separated, no header row, columns = [label, text].
# encoding='utf-8-sig' strips a stray BOM character that appears at the
# start of the file (and, oddly, on two mid-file rows in the test set).
train_df = pd.read_csv(
    "/mnt/user-data/uploads/training_data.csv",
    sep="\t", header=None, names=["label", "text"], encoding="utf-8-sig"
)
test_df = pd.read_csv(
    "/mnt/user-data/uploads/testing_data.csv",
    sep="\t", header=None, names=["label", "text"], encoding="utf-8-sig"
)

# Clean up label column: strip stray BOM chars / whitespace, cast to str first
train_df["label"] = train_df["label"].astype(str).str.strip().astype(int)

print(f"Training set: {train_df.shape[0]} rows")
print(train_df["label"].value_counts())
print(f"Testing set: {test_df.shape[0]} rows")

# ---------------------------------------------------------------------------
# 2. Train / validation split (to honestly estimate generalization accuracy)
# ---------------------------------------------------------------------------
X = train_df["text"]
y = train_df["label"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# ---------------------------------------------------------------------------
# 3. Build pipeline: TF-IDF + Logistic Regression
# ---------------------------------------------------------------------------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),      # unigrams + bigrams
        min_df=2,                # ignore ultra-rare tokens (likely noise)
        max_df=0.9,               # ignore near-universal tokens
        sublinear_tf=True,
    )),
    ("clf", LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE,
    )),
])

# Small grid search over regularization strength, using 5-fold CV on the
# training split only (validation split stays untouched for final estimate).
param_grid = {"clf__C": [1, 3, 10]}
grid = GridSearchCV(pipeline, param_grid, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train, y_train)

print("\nBest CV params:", grid.best_params_)
print(f"Best CV accuracy (mean over 5 folds): {grid.best_score_:.4f}")

best_model = grid.best_estimator_

# ---------------------------------------------------------------------------
# 4. Evaluate on held-out validation split
# ---------------------------------------------------------------------------
y_val_pred = best_model.predict(X_val)
val_acc = accuracy_score(y_val, y_val_pred)
print(f"\nHeld-out validation accuracy: {val_acc:.4f}")
print("\nClassification report (validation):")
print(classification_report(y_val, y_val_pred, target_names=["fake (0)", "real (1)"]))
print("Confusion matrix (validation):")
print(confusion_matrix(y_val, y_val_pred))

# ---------------------------------------------------------------------------
# 5. Refit on ALL training data (train + validation) for the final model
#    used to predict the actual test set -- more data = better model.
# ---------------------------------------------------------------------------
final_model = grid.best_estimator_
final_model.fit(X, y)

# ---------------------------------------------------------------------------
# 6. Predict on the test set
# ---------------------------------------------------------------------------
test_predictions = final_model.predict(test_df["text"])
print(f"\nPredicted label distribution on test set:")
print(pd.Series(test_predictions).value_counts())

# ---------------------------------------------------------------------------
# 7. Write output file, respecting original format exactly
#    (tab-separated, no header, no index, CRLF line endings preserved,
#    original text column untouched).
# ---------------------------------------------------------------------------
with open("/mnt/user-data/uploads/testing_data.csv", "r", encoding="utf-8-sig", newline="") as f:
    raw_lines = f.read().split("\r\n")
    if raw_lines and raw_lines[-1] == "":
        raw_lines = raw_lines[:-1]

assert len(raw_lines) == len(test_predictions), (len(raw_lines), len(test_predictions))

out_lines = []
for line, pred in zip(raw_lines, test_predictions):
    # Split off only the first field (the label); keep the rest of the line
    # (the headline text) byte-for-byte identical.
    _, _, rest = line.partition("\t")
    out_lines.append(f"{pred}\t{rest}")

output_path = "/mnt/user-data/outputs/testing_data_predictions.csv"
with open(output_path, "w", encoding="utf-8", newline="") as f:
    f.write("\r\n".join(out_lines) + "\r\n")

print(f"\nWrote predictions to {output_path}")

# Save accuracy estimate summary to a text file for the deliverable
with open("/mnt/user-data/outputs/accuracy_estimate.txt", "w") as f:
    f.write("Fake News Classifier - Accuracy Estimate\n")
    f.write("=========================================\n\n")
    f.write(f"Model: TF-IDF (1-2 grams) + Logistic Regression\n")
    f.write(f"Best hyperparameters (5-fold CV grid search): {grid.best_params_}\n")
    f.write(f"5-fold cross-validation accuracy (train split): {grid.best_score_:.4f}\n")
    f.write(f"Held-out validation accuracy (20% split, unseen during training): {val_acc:.4f}\n\n")
    f.write("Classification report (validation set):\n")
    f.write(classification_report(y_val, y_val_pred, target_names=["fake (0)", "real (1)"]))
    f.write("\nConfusion matrix (validation set) [rows=true, cols=pred]:\n")
    f.write(str(confusion_matrix(y_val, y_val_pred)))
    f.write(f"\n\nEstimated accuracy on testing_data.csv: ~{val_acc*100:.1f}% "
            f"(based on held-out validation performance; the test set is drawn "
            f"from a similar distribution/source as training data).\n")

print("Done.")
