# Emotion Detector (Multiclass NLP)

A multiclass text classification project that predicts the emotion in an English sentence
(sadness, joy, love, anger, fear or surprise), deployed as a Streamlit web app.

## Links
- **Live App:** APNA-APP-LINK
- **GitHub Repository:** APNA-GITHUB-LINK
- **Dataset (Kaggle):** https://www.kaggle.com/datasets/parulpandey/emotion-dataset
- **Original paper:** Saravia et al., CARER: Contextualized Affect Representations for Emotion Recognition (EMNLP 2018)

## Dataset
- 20,000 English sentences (16,000 training, 2,000 validation, 2,000 test), 6 classes
- Input column: `text` | Target column: `emotion`
- Imbalanced classes: joy 6,761 | sadness 5,797 | anger 2,709 | fear 2,373 | love 1,641 | surprise 719
- Missing values: none. 1 exact duplicate and 51 texts with conflicting labels were removed (19,897 remaining)

## Method
- Preprocessing: lowercase, remove URLs/numbers/punctuation, stopword removal (negations like "not" kept), Porter stemming
- Representation: TF-IDF (unigrams + bigrams, 15,000 features)
- Models: Multinomial Naive Bayes, Logistic Regression, Linear SVM (class weights used for imbalance)
- The best model is chosen on the validation set and reported on the untouched test set
- Linear SVM is calibrated so that the app can show real probabilities

## Results (test set)
| Model | Accuracy | Precision | Recall | F1 (weighted) | Macro-F1 |
|---|---|---|---|---|---|
| **Linear SVM (best)** | 88.27% | 88.84% | 88.27% | 88.45% | 84.17% |
| Logistic Regression | 87.81% | 88.34% | 87.81% | 88.00% | 83.55% |
| Multinomial Naive Bayes | 80.06% | 82.16% | 80.06% | 77.84% | 65.54% |

Confusion matrices: `cm_*.png`. Full table: `model_comparison.csv`.

## Files
- `prepare_data.py` - merges the 3 Kaggle CSV files into `emotion_data.csv`
- `train.py` - preprocessing, training, evaluation, saving the best model
- `utils.py` - text cleaning function
- `app.py` - Streamlit web app
- `model.pkl`, `vectorizer.pkl` - saved model and TF-IDF vectorizer

## Run locally
    pip install -r requirements.txt
    python train.py
    streamlit run app.py
