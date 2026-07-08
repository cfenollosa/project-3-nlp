# Fake News Detection Using NLP

Classificador de manchetes de notícias (binário) usando **TF-IDF + Logistic Regression**.

## Objetivo
Treinar um modelo para classificar headlines com os rótulos usados neste projeto:
- `0` = **fake**
- `1` = **real**

## Estrutura atual

```
/home/runner/work/project-3-nlp/project-3-nlp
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

## Setup local

```bash
cd /home/runner/work/project-3-nlp/project-3-nlp
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
pip install -r requirements.txt
```

## Treino

```bash
PYTHONPATH=src python scripts/train.py \
  --train-data dataset/training_data.csv \
  --model-out models/logistic_regression.joblib \
  --vectorizer-out models/tfidf_vectorizer.joblib
```

O script:
1. faz split treino/validação;
2. imprime métricas de validação (accuracy/precision/recall/f1);
3. refaz treino no dataset completo;
4. salva modelo e vetorizar em `models/`.

## Predição

```bash
PYTHONPATH=src python scripts/predict.py \
  --test-data dataset/testing_data.csv \
  --model models/logistic_regression.joblib \
  --vectorizer models/tfidf_vectorizer.joblib \
  --output testing_predicted.csv
```

## Testes

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_*.py' -v
```

## Notebook

`NLP_Fake_News_Project.ipynb` continua no repositório para exploração e histórico analítico.
A execução reprodutível para treino/predição agora é feita pelos scripts em `scripts/`.
