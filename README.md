# Fake News Detection Using NLP  
_(IronHack Mini Project)_

A machine learning project to classify news headlines as **real** or **fake** using **TF-IDF text vectorization** and multiple ML algorithms.  
This repository includes preprocessing, model training, evaluation, and generation of predictions for the test dataset.

---

## �� Project Overview

The goal of this project is to:

- Build an NLP model that predicts whether a headline is **real (0)** or **fake (1)**  
- Test several ML models and compare performance  
- Tune the best-performing algorithms  
- Generate predictions for an unseen test dataset  
- Save the final model + TF-IDF vectorizer for reuse  

---

## �� Dataset

The bootcamp provided two CSVs:

- `training_data.csv` → contains headlines + labels  
- `testing_data.csv` → contains headlines only  

Columns:

| Column      | Description                       |
|-------------|-----------------------------------|
| `headline`  | Text of the news headline         |
| `label`     | 0 = real, 1 = fake (train only)   |

An **80/20 split** was used for training and validation.

---

## �� Text Preprocessing

Preprocessing includes:

- Lowercasing  
- Removing punctuation and symbols  
- Stripping extra whitespace  
- TF-IDF handles tokenization + weighting  

---

## �� Machine Learning Models Tested

All models were trained using TF-IDF features:

- Logistic Regression  
- LinearSVC  
- Multinomial Naive Bayes  
- Random Forest  
- XGBoost  

**Best baseline models:**  
- Logistic Regression ~93.2 percent  
- LinearSVC ~93.4 percent  

---

## �� Hyperparameter Tuning

Using GridSearchCV with 3-fold cross-validation, the best tuned models were:

- **Logistic Regression (tuned)** → ~93.8 percent accuracy  
- **LinearSVC (tuned)** → ~93.6 percent accuracy  

Final chosen model: **Tuned Logistic Regression**

---

## �� Final Model Workflow

1. Fit TF-IDF on full training data  
2. Train the tuned Logistic Regression model  
3. Transform the test headlines  
4. Predict labels  
5. Replace the placeholder values in the submission template  
6. Save predictions as `testing_predicted.csv`  
7. Save model + vectorizer (.pkl files)  

---

## ▶️ How To Run This Project

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd <your-project-folder>
```

### 2. Create a Virtual Environment (optional but recommended)

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Typical libraries include:

- pandas  
- numpy  
- scikit-learn  
- xgboost  
- matplotlib/seaborn (optional)  

### 4. Add Your Data

Place:

```
data/training_data.csv  
data/testing_data.csv
```

### 5. Run Notebook or Scripts

If using Jupyter:

```bash
jupyter notebook
```

Or if you have python scripts such as `train_model.py`:

```bash
python train_model.py
```

---

## �� Suggested Folder Structure

```
.
├── data/
│   ├── training_data.csv
│   └── testing_data.csv
├── notebooks/
│   └── NLP_Fake_News_Project.ipynb
├── models/
│   ├── tfidf_vectorizer.pkl
│   └── logistic_regression_tuned.pkl
├── reports/
│   └── NLP_Project_Presentation.pdf
├── testing_predicted.csv
├── requirements.txt
└── README.md
```

---

## �� Future Improvements

- Fine-tuning transformer models like BERT or RoBERTa  
- Adding character-level features  
- Combining TF-IDF with pretrained embeddings  
- Deploying as a FastAPI or Streamlit app  

---

## �� Team

- Diogo  
- Gabriele  
- Natasha  
- Rafael  