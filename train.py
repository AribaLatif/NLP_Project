"""Step 2: Train, evaluate, compare and save the best model."""
import joblib
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             classification_report, confusion_matrix, ConfusionMatrixDisplay)
from utils import clean_text

# ---------------- 1. LOAD DATA ----------------
# Source: https://www.kaggle.com/datasets/parulpandey/emotion-dataset
df = pd.read_csv("emotion_data.csv")
print("Input column : text\nTarget column: emotion\n")

# ---------------- 2. DATASET INFO ----------------
print("Shape:", df.shape)
df.info()
print("\nClass distribution:\n", df["emotion"].value_counts())
print("\nMissing values:\n", df.isnull().sum())
print("\nExact duplicate rows:", df.duplicated(subset=["text", "emotion"]).sum())
conflict = df.groupby("text")["emotion"].nunique()
conflict = conflict[conflict > 1].index
print("Texts with conflicting labels:", len(conflict))

df["emotion"].value_counts().plot(kind="bar", color="steelblue", title="Class Distribution")
plt.ylabel("Samples"); plt.tight_layout()
plt.savefig("class_distribution.png"); plt.close()

# Remove conflicting-label texts (label noise), missing values and duplicates
df = df.dropna()
df = df[~df["text"].isin(conflict)].drop_duplicates(subset="text").reset_index(drop=True)
print("Shape after cleaning:", df.shape)

# ---------------- 3. PREPROCESSING ----------------
df["clean_text"] = df["text"].apply(clean_text)
df = df[df["clean_text"].str.strip() != ""]
print("\nOriginal :", df["text"].iloc[0])
print("Cleaned  :", df["clean_text"].iloc[0])

# ---------------- 4. SPLITS + TF-IDF ----------------
train = df[df["split"] == "training"]
val = df[df["split"] == "validation"]
test = df[df["split"] == "test"]
print(f"\nTrain {len(train)} | Validation {len(val)} | Test {len(test)}")

vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 2), sublinear_tf=True)
Xtr = vectorizer.fit_transform(train["clean_text"])
Xva = vectorizer.transform(val["clean_text"])
Xte = vectorizer.transform(test["clean_text"])
print("TF-IDF matrix:", Xtr.shape)

# ---------------- 5. TRAIN + EVALUATE ----------------
# class_weight="balanced" helps the model with rare classes (surprise, love).
models = {
    "Multinomial Naive Bayes": MultinomialNB(alpha=0.3),
    "Logistic Regression": LogisticRegression(max_iter=2000, C=10, class_weight="balanced"),
    "Linear SVM": LinearSVC(C=0.5, class_weight="balanced"),
}
labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]
rows, fitted = [], {}

for name, model in models.items():
    model.fit(Xtr, train["emotion"])
    val_f1 = f1_score(val["emotion"], model.predict(Xva), average="macro")
    pred = model.predict(Xte)
    y = test["emotion"]
    fitted[name] = model
    rows.append({
        "Model": name,
        "Val Macro-F1": val_f1,
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, average="weighted"),
        "Recall": recall_score(y, pred, average="weighted"),
        "F1-score": f1_score(y, pred, average="weighted"),
        "Macro-F1": f1_score(y, pred, average="macro"),
    })
    print(f"\n=========== {name} (test set) ===========")
    print(classification_report(y, pred, labels=labels))
    cm = confusion_matrix(y, pred, labels=labels)
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(cmap="Blues", xticks_rotation=30)
    plt.title(f"Confusion Matrix - {name}"); plt.tight_layout()
    plt.savefig(f"cm_{name.replace(' ', '_')}.png"); plt.close()

# ---------------- 6. COMPARE + SAVE BEST ----------------
# The best model is chosen using the VALIDATION set (not the test set).
results = pd.DataFrame(rows).sort_values("Val Macro-F1", ascending=False).reset_index(drop=True)
print("\n", results.round(4).to_string(index=False))
results.to_csv("model_comparison.csv", index=False)

best_name = results.loc[0, "Model"]
print("\nBest model (by validation macro-F1):", best_name)
final_model = fitted[best_name]
if not hasattr(final_model, "predict_proba"):
    # LinearSVM has no probabilities, so we calibrate it to get real confidence scores.
    from sklearn.calibration import CalibratedClassifierCV
    final_model = CalibratedClassifierCV(models[best_name], cv=5).fit(Xtr, train["emotion"])
    cal_acc = accuracy_score(test["emotion"], final_model.predict(Xte))
    print(f"Calibrated {best_name} test accuracy: {cal_acc:.4f}")
joblib.dump(final_model, "model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
print("Saved model.pkl and vectorizer.pkl")
