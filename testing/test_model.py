import pickle
from pathlib import Path

import pytest
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from cleaning import clean_text
from train_model import load_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def artifacts():
    with (PROJECT_ROOT / "model" / "model.pkl").open("rb") as file:
        model = pickle.load(file)

    with (PROJECT_ROOT / "model" / "vectorizer.pkl").open("rb") as file:
        vectorizer = pickle.load(file)

    return model, vectorizer


def classify(message, model, vectorizer):
    features = vectorizer.transform([clean_text(message)])
    prediction = model.predict(features)[0]
    probabilities = model.predict_proba(features)[0]
    return prediction, probabilities


def test_model_and_vectorizer_load(artifacts):
    model, vectorizer = artifacts

    assert callable(model.predict)
    assert callable(vectorizer.transform)


def test_obvious_prize_message_is_spam(artifacts):
    model, vectorizer = artifacts
    message = "Congratulations! You have won a free prize. Call now to claim your reward!"

    prediction, _ = classify(message, model, vectorizer)

    assert prediction == 1  # 1 means spam


def test_normal_message_is_not_spam(artifacts):
    model, vectorizer = artifacts
    message = "Hey, are we still meeting for lunch today?"

    prediction, _ = classify(message, model, vectorizer)

    assert prediction == 0  # 0 means ham / not spam


def test_probabilities_are_valid(artifacts):
    model, vectorizer = artifacts
    _, probabilities = classify("You have won a prize!", model, vectorizer)

    assert all(0 <= float(value) <= 1 for value in probabilities)
    assert sum(probabilities) == pytest.approx(1.0)


def test_quality_on_held_out_data(artifacts):
    model, vectorizer = artifacts
    data = load_data(str(PROJECT_ROOT / "spam.csv"))
    data["clean_message"] = data["message"].apply(clean_text)

    _, X_test, _, y_test = train_test_split(
        data["clean_message"],
        data["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=data["label_num"],
    )

    predictions = model.predict(vectorizer.transform(X_test))

    assert accuracy_score(y_test, predictions) >= 0.95
    assert precision_score(y_test, predictions) >= 0.95
    assert recall_score(y_test, predictions) >= 0.75