"""
train_model.py
---------------
Trains an SMS/Email Spam Classifier using Naive Bayes.

Pipeline:
1. Load dataset (spam.csv - SMS Spam Collection dataset)
2. Clean + preprocess text (lowercase, remove punctuation/numbers,
   tokenize, remove stopwords, stem)
3. Convert text to numeric features using TF-IDF
4. Train a Multinomial Naive Bayes classifier
5. Evaluate accuracy on a held-out test set
6. Save the trained model + vectorizer to disk (model/ folder)
   so the Flask app can load them instantly without retraining.

Run with:  python train_model.py
"""

import pickle

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from cleaning import clean_text

MAX_FEATURES = 3000
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(path: str = "spam.csv") -> pd.DataFrame:
    # The classic Kaggle SMS Spam Collection csv has some extra empty columns
    df = pd.read_csv(path, encoding="latin-1")
    df = df.iloc[:, :2]
    df.columns = ["label", "message"]
    df = df.drop_duplicates()
    df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def main():
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Spam SMS Classifier")

    print("Loading data...")
    df = load_data()
    print(f"Total messages: {len(df)}  |  Spam: {df['label_num'].sum()}  |  Ham: {(df['label_num']==0).sum()}")

    print("Cleaning text (tokenization + stopword removal + stemming)...")
    df["clean_message"] = df["message"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["label_num"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label_num"],
    )

    print("Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=MAX_FEATURES)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    candidates = [
        ("Multinomial Naive Bayes", MultinomialNB()),
        ("Logistic Regression", LogisticRegression(max_iter=1000)),
    ]
    results = []

    for model_name, model in candidates:
        print(f"\nTraining {model_name}...")
        with mlflow.start_run(run_name=model_name):
            model.fit(X_train_vec, y_train)
            predictions = model.predict(X_test_vec)
            metrics = {
                "accuracy": accuracy_score(y_test, predictions),
                "precision": precision_score(y_test, predictions, zero_division=0),
                "recall": recall_score(y_test, predictions, zero_division=0),
                "f1": f1_score(y_test, predictions, zero_division=0),
            }

            mlflow.log_params(
                {
                    "model_name": model_name,
                    "max_features": MAX_FEATURES,
                    "test_size": TEST_SIZE,
                    "random_state": RANDOM_STATE,
                }
            )
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name="model")
            mlflow.sklearn.log_model(vectorizer, name="vectorizer")

            print(
                f"{model_name} -> Accuracy: {metrics['accuracy']:.4f}  "
                f"Precision: {metrics['precision']:.4f}"
            )
            results.append((metrics["accuracy"], model_name, model, predictions, metrics))

    # Pick the better performing model automatically (Naive Bayes usually wins here)
    _, best_name, best_model, best_pred, best_metrics = max(results, key=lambda result: result[0])

    print(f"\n>>> Best model: {best_name} <<<")
    print("\nClassification report:\n", classification_report(y_test, best_pred, target_names=["ham", "spam"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, best_pred))

    print("\nSaving model + vectorizer to model/ folder...")
    with open("model/model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    with open("model/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    with open("model/model_info.txt", "w") as f:
        f.write(f"Model: {best_name}\nAccuracy: {best_metrics['accuracy']:.4f}\n")

    print("Done! Model saved as model/model.pkl and model/vectorizer.pkl")


if __name__ == "__main__":
    main()
