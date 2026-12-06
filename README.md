# Spam SMS Classifier: Flask, Docker, CI/CD and MLflow

[![CI](https://github.com/Purvasalunk1344/Spam-SMS-Classifier/actions/workflows/ci.yaml/badge.svg)](https://github.com/Purvasalunk1344/Spam-SMS-Classifier/actions/workflows/ci.yaml)

A web app that tells you whether a text message is **Spam** or **Not Spam**, with a confidence score. The model is a small scikit-learn classifier. The main focus of this repository is the **engineering around it**: tests, a Docker image, a CI/CD pipeline that deploys automatically, and experiment tracking.

**Live demo:** https://spam-sms-classifier-by84.onrender.com
The demo runs on a free instance that sleeps when idle, so the first request can take about a minute.

> **Credit:** the original model and app come from [Mandar1981/Spam-SMS-Classifier](https://github.com/Mandar1981/Spam-SMS-Classifier). This fork adds the shared preprocessing module, tests, Docker, the CI/CD pipeline, deployment and MLflow tracking, which I built as a hands-on DevOps and MLOps learning project.

## Contents
- [What this project demonstrates](#what-this-project-demonstrates)
- [How it works](#how-it-works)
- [Model results](#model-results)
- [Architecture](#architecture)
- [Project structure](#project-structure)
- [Run locally](#run-locally)
- [Train and track experiments](#train-and-track-experiments)
- [Test and lint](#test-and-lint)
- [Docker](#docker)
- [CI/CD pipeline](#cicd-pipeline)

## What this project demonstrates

| Area | What was done |
|---|---|
| **Code quality** | Text cleaning lives in one shared module, so training and prediction cannot drift apart. Ruff lints the code. |
| **Testing** | pytest covers text cleaning, the saved model (including a quality gate on held-out data) and the Flask app. |
| **Docker** | A slim Python image serves the app with Gunicorn. |
| **CI** | GitHub Actions lints, tests and builds the image on every push and pull request. |
| **CD** | On a merge to `main`, the image is published to GitHub Container Registry and Render is redeployed through a deploy hook. |
| **MLOps** | MLflow records the parameters, metrics and artifacts of every training run. |

## How it works

1. **Training** (`train_model.py`) reads `spam.csv`, cleans each message, and converts it to TF-IDF features. It trains Multinomial Naive Bayes and Logistic Regression on the same stratified 80/20 split, then saves the model with the higher accuracy together with its fitted vectorizer.
2. **Serving** (`app.py`) loads the saved model and vectorizer. A submitted message goes through the same cleaning function, the vectorizer and the model. The page then shows the verdict and confidence.
3. **Shared preprocessing** (`cleaning.py`) lowercases text, removes punctuation and digits, drops English stopwords and stems words. It is used by both training and serving.

## Model results

Results from the baseline training run (1,034 held-out messages, 131 of them spam):

| Model | Accuracy | Precision (spam) | Recall (spam) |
|---|---|---|---|
| Multinomial Naive Bayes (**selected**) | 97.2% | 98.1% | 79% |
| Logistic Regression | 96.6% | 100% | about 73% |

Confusion matrix for the selected model: 901 normal messages correctly allowed, 2 wrongly flagged as spam, 104 spam caught and 27 missed.

Only about 1 in 8 messages in the dataset is spam, so accuracy alone is misleading. A model that labelled everything "Not Spam" would still score about 87%. Precision and recall are tracked as well. Recall is the weak point: about 1 in 5 spam messages gets through. The model was trained on English SMS and is unreliable on other languages and on disguised spelling.

Figures can change if you retrain with different settings. MLflow keeps the history of every run.

## Architecture

```mermaid
flowchart LR
    data[spam.csv] --> train[train_model.py]
    train --> clean[cleaning.py]
    clean --> tfidf[TF-IDF vectorizer]
    tfidf --> nb[Naive Bayes]
    tfidf --> lr[Logistic Regression]
    nb --> select[Evaluate and select best]
    lr --> select
    nb -. params, metrics, models .-> mlflow[(MLflow tracking)]
    lr -. params, metrics, models .-> mlflow
    select --> artifacts[model.pkl and vectorizer.pkl]

    user[User message] --> flask[Flask app]
    artifacts --> flask
    flask --> clean2[cleaning.py and TF-IDF]
    clean2 --> verdict[Verdict and confidence]
    verdict --> user
```

```mermaid
flowchart LR
    pr[Pull request] --> ci[Lint and test]
    push[Push to main] --> ci
    ci --> build[Build Docker image]
    build -->|main only| ghcr[Publish to GHCR]
    ghcr --> hook[Call Render deploy hook]
    hook --> live[Live app updated]
```

## Project structure

```text
.
├── app.py                  # Flask web application
├── cleaning.py             # Shared text preprocessing
├── train_model.py          # Train, evaluate, select and log both models
├── spam.csv                # SMS Spam Collection dataset
├── model/
│   ├── model.pkl           # Saved classifier
│   ├── vectorizer.pkl      # Fitted TF-IDF vectorizer
│   └── model_info.txt      # Selected model and its accuracy
├── templates/index.html    # Web interface
├── testing/                # pytest tests
├── requirements.txt        # Runtime dependencies
├── dev_req.txt             # Development dependencies (tests, MLflow)
├── Dockerfile
└── .github/workflows/ci.yaml
```

## Run locally

Python 3.10 is used by the Docker image and CI. Commands below are for PowerShell, run from the project root.

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
python app.py
```

Open http://127.0.0.1:5000. This uses Flask's development server. Deployments use Gunicorn.

## Train and track experiments

```powershell
python -m pip install -r dev_req.txt
python train_model.py
```

Training writes the selected model and vectorizer to `model/` and logs two runs, one per algorithm, to a local `mlflow.db` database. Each run records its parameters, accuracy, precision, recall, F1, the model and the vectorizer.

To compare runs, start the MLflow interface from the project root in a second terminal:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Open http://127.0.0.1:5001 and select the **Spam SMS Classifier** experiment. Always start the interface with the same database address, otherwise it shows a different, empty set of runs.

`mlflow.db` and `mlruns/` are local files and are not committed.

## Test and lint

```powershell
python -m pip install -r requirements.txt -r dev_req.txt ruff
python -m nltk.downloader stopwords
python -m ruff check app.py cleaning.py train_model.py testing
python -m pytest -v
```

These are the same commands CI runs.

| Test file area | What it checks |
|---|---|
| Cleaning | Lowercasing, punctuation, digits, stopwords, empty and whitespace-only input |
| Model | Files load, obvious spam and normal messages, valid probabilities, minimum accuracy, precision and recall on held-out data |
| App | Home page, spam and normal verdicts, confidence value, blank input |

## Docker

```powershell
docker build -t spam-sms-classifier:local .
docker run --rm -p 5000:5000 spam-sms-classifier:local
```

Open http://127.0.0.1:5000. The image contains the app, the saved model files and the NLTK stopwords, and serves the app with Gunicorn. The `-p 5000:5000` part maps the container's port to your computer. Without it the app is unreachable from your browser.

A published image is available from GitHub Container Registry:

```powershell
docker pull ghcr.io/purvasalunk1344/spam-sms-classifier:latest
```

## CI/CD pipeline

The workflow in `.github/workflows/ci.yaml` has four jobs. Each one runs only if the one before it passed.

| Job | Runs on | Purpose |
|---|---|---|
| Lint and test | Every push and pull request | Ruff and pytest on a clean machine |
| Build Docker image | Every push and pull request | Proves the Dockerfile still works |
| Publish image to GHCR | Pushes to `main` only | Pushes `latest` and a commit-SHA tag |
| Deploy to Render | Pushes to `main` only | Calls the Render deploy hook |

To reproduce the deployment:
1. Create a Render web service from the GHCR image.
2. Copy the service's deploy hook and save it as a GitHub Actions repository secret named `RENDER_DEPLOY_HOOK`.
3. Merge into `main`. Render's Events tab shows "Triggered via Deploy Hook".

No credentials are stored in the repository. To go back to an earlier version, use Render's rollback or deploy an older commit-SHA tag.

