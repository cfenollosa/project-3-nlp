#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from fake_news.pipeline import fit_full_and_save, train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train fake news classifier")
    parser.add_argument(
        "--train-data",
        default="dataset/training_data.csv",
        help="Path to tab-separated training data",
    )
    parser.add_argument(
        "--model-out",
        default="models/logistic_regression.joblib",
        help="Output path for trained model",
    )
    parser.add_argument(
        "--vectorizer-out",
        default="models/tfidf_vectorizer.joblib",
        help="Output path for trained vectorizer",
    )
    args = parser.parse_args()

    _, _, result = train_and_evaluate(args.train_data)
    print(f"Validation accuracy:  {result.accuracy:.4f}")
    print(f"Validation precision: {result.precision:.4f}")
    print(f"Validation recall:    {result.recall:.4f}")
    print(f"Validation f1:        {result.f1:.4f}")

    model_path, vectorizer_path = fit_full_and_save(
        train_path=args.train_data,
        model_output_path=args.model_out,
        vectorizer_output_path=args.vectorizer_out,
    )
    print(f"Saved model to: {Path(model_path).resolve()}")
    print(f"Saved vectorizer to: {Path(vectorizer_path).resolve()}")


if __name__ == "__main__":
    main()
