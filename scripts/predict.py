#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

from fake_news.pipeline import predict_file


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate predictions for test headlines")
    parser.add_argument(
        "--test-data",
        default="dataset/testing_data.csv",
        help="Path to tab-separated test data",
    )
    parser.add_argument(
        "--model",
        default="models/logistic_regression.joblib",
        help="Path to trained model",
    )
    parser.add_argument(
        "--vectorizer",
        default="models/tfidf_vectorizer.joblib",
        help="Path to trained vectorizer",
    )
    parser.add_argument(
        "--output",
        default="testing_predicted.csv",
        help="Output path for predictions",
    )
    args = parser.parse_args()

    output_path = predict_file(
        test_path=args.test_data,
        model_path=args.model,
        vectorizer_path=args.vectorizer,
        output_path=args.output,
    )
    print(f"Saved predictions to: {Path(output_path).resolve()}")


if __name__ == "__main__":
    main()
