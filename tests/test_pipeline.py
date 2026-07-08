from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fake_news.pipeline import (
    build_vectorizer,
    clean_text,
    fit_full_and_save,
    load_testing_data,
    load_training_data,
    predict_file,
)


class PipelineTests(unittest.TestCase):
    def test_clean_text_normalizes_string(self) -> None:
        cleaned = clean_text("Hello, NLP! 2026")
        self.assertEqual(cleaned, "hello nlp")

    def test_load_training_data_sets_expected_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = Path(tmpdir) / "train.csv"
            train_path.write_text("0\tfake title\n1\treal title\n", encoding="utf-8")
            df = load_training_data(train_path)
            self.assertListEqual(list(df.columns), ["label", "headline"])
            self.assertEqual(df.shape, (2, 2))

    def test_predict_file_generates_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            train_path = tmp / "train.csv"
            test_path = tmp / "test.csv"
            model_path = tmp / "model.joblib"
            vectorizer_path = tmp / "vectorizer.joblib"
            output_path = tmp / "predictions.csv"

            train_rows = [
                "0\tfake story now",
                "0\tfake report claims",
                "0\tfalse headline today",
                "0\tmisleading article here",
                "0\tunverified claim spreads",
                "1\treuters confirms update",
                "1\tofficial report published",
                "1\treal event happened",
                "1\tconfirmed sources say",
                "1\tgovernment statement issued",
            ]
            train_path.write_text("\n".join(train_rows) + "\n", encoding="utf-8")
            test_path.write_text("2\tconfirmed update from source\n2\tfake rumor online\n", encoding="utf-8")

            fit_full_and_save(train_path, model_path, vectorizer_path)
            predicted = predict_file(test_path, model_path, vectorizer_path, output_path)
            df = load_testing_data(predicted)

            self.assertTrue(predicted.exists())
            self.assertEqual(df.shape[0], 2)
            self.assertTrue(set(df["label"].unique()).issubset({0, 1}))

    def test_build_vectorizer_allows_low_min_df_for_small_datasets(self) -> None:
        vectorizer = build_vectorizer(max_features=None, min_df=1, max_df=1.0)
        matrix = vectorizer.fit_transform(["a true headline", "a fake headline"])
        self.assertEqual(matrix.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
