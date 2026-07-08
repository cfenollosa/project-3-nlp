from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class EvaluationResult:
    accuracy: float
    precision: float
    recall: float
    f1: float


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_training_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "headline"])
    if df[["label", "headline"]].isnull().any().any():
        raise ValueError("Training data contains null values.")
    return df


def load_testing_data(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", header=None, names=["label", "headline"])
    if "headline" not in df.columns:
        raise ValueError("Testing data has invalid format.")
    return df


def build_vectorizer(
    max_features: int | None = 5000,
    min_df: int = 5,
    max_df: float = 0.9,
    ngram_range: tuple[int, int] = (1, 2),
) -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=ngram_range,
        preprocessor=clean_text,
    )


def _resolve_min_df(sample_count: int) -> int:
    return 5 if sample_count >= 50 else 1


def train_and_evaluate(
    train_path: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[TfidfVectorizer, LogisticRegression, EvaluationResult]:
    df = load_training_data(train_path)
    X = df["headline"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    vectorizer = build_vectorizer(min_df=_resolve_min_df(len(df)))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, C=5, random_state=random_state)
    model.fit(X_train_tfidf, y_train)

    predictions = model.predict(X_test_tfidf)
    result = EvaluationResult(
        accuracy=accuracy_score(y_test, predictions),
        precision=precision_score(y_test, predictions),
        recall=recall_score(y_test, predictions),
        f1=f1_score(y_test, predictions),
    )

    return vectorizer, model, result


def fit_full_and_save(
    train_path: str | Path,
    model_output_path: str | Path,
    vectorizer_output_path: str | Path,
    random_state: int = 42,
) -> tuple[Path, Path]:
    df = load_training_data(train_path)
    X = df["headline"]
    y = df["label"]

    vectorizer = build_vectorizer(min_df=_resolve_min_df(len(df)))
    X_tfidf = vectorizer.fit_transform(X)

    model = LogisticRegression(max_iter=1000, C=5, random_state=random_state)
    model.fit(X_tfidf, y)

    model_output_path = Path(model_output_path)
    vectorizer_output_path = Path(vectorizer_output_path)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    vectorizer_output_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_output_path)
    joblib.dump(vectorizer, vectorizer_output_path)
    return model_output_path, vectorizer_output_path


def predict_file(
    test_path: str | Path,
    model_path: str | Path,
    vectorizer_path: str | Path,
    output_path: str | Path,
) -> Path:
    test_df = load_testing_data(test_path)
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)

    X_test = test_df["headline"].astype(str)
    X_test_tfidf = vectorizer.transform(X_test)
    test_df["label"] = model.predict(X_test_tfidf)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(output_path, sep="\t", header=False, index=False)
    return output_path
