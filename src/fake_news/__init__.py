"""Fake news NLP package."""

from .pipeline import (
    build_vectorizer,
    clean_text,
    fit_full_and_save,
    load_testing_data,
    load_training_data,
    predict_file,
    train_and_evaluate,
)

__all__ = [
    "build_vectorizer",
    "clean_text",
    "fit_full_and_save",
    "load_testing_data",
    "load_training_data",
    "predict_file",
    "train_and_evaluate",
]
