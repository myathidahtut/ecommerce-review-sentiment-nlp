# E-Commerce Review Sentiment Classification

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/spaCy-09A3D5?style=for-the-badge&logo=spacy&logoColor=white" alt="spaCy" />
</p>

**MSc Big Data coursework**

An end-to-end NLP pipeline that classifies e-commerce customer reviews as positive, negative, or neutral, comparing a fine-tuned transformer against a classical TF-IDF baseline.

## Problem

Correctly classifying review sentiment affects product trustworthiness, brand perception, and the customer's buying decision — useful for sellers reviewing listing quality and platforms surfacing trustworthy products.

**Data**: [Amazon reviews dataset](https://www.kaggle.com/datasets/tarkkaanko/amazon/data) (Kaggle).

## Approach

- Balanced the rating distribution by sampling 100 reviews each from the 1-, 4-, and 5-star classes and keeping all 2- and 3-star reviews, then mapped ratings to Negative / Neutral / Positive labels.
- **Path A — TF-IDF + Logistic Regression**: spaCy for tokenization/lemmatization and stopword removal, TF-IDF vectorization (top 1,000 terms), Logistic Regression classifier.
- **Path B — Transformer**: fine-tuned DistilBERT via Hugging Face `transformers`/`datasets`/`evaluate`.

## Results

| Model | Accuracy |
| :--- | :---: |
| **Transformer (DistilBERT)** | **63%** |
| TF-IDF + Logistic Regression | 55% |

The transformer model is meaningfully more accurate but far more expensive to train; the TF-IDF baseline trains quickly with fewer resources at a real accuracy cost. Recommendation: use the transformer when training time/compute isn't the binding constraint, and fall back to sampling + TF-IDF when it is.

## Tools

Python, pandas, scikit-learn, spaCy, PyTorch, Hugging Face Transformers / Datasets / Evaluate

## Run it locally

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook review_sentiment_nlp.ipynb
```
