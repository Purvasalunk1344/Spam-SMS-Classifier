# Spam SMS Classifier

A Flask web application that predicts whether a text message is **Spam** or **Not Spam**. The project includes a model-training pipeline, automated tests, a Docker image, and a GitHub Actions workflow for publishing the image to GitHub Container Registry (GHCR) and triggering a Render deployment.

## What it does

The training script reads the SMS Spam Collection data from `spam.csv`, preprocesses the messages, and converts them to TF-IDF features. It trains Multinomial Naive Bayes and Logistic Regression models, evaluates both on the same stratified test split, and saves the model with the higher accuracy along with its fitted vectorizer.

The Flask app loads the saved model and vectorizer. When a user submits a message, the app applies the same text cleaning, transforms it with TF-IDF, predicts a class, and displays the result and confidence.

Training runs are logged to a local MLflow experiment named **Spam SMS Classifier**. Each model run records its parameters, accuracy, precision, recall, F1 score, model, and vectorizer.

## Architecture

```mermaid
flowchart LR
    data[spam.csv] --> train[train_model.py]
    train --> clean[clean_text preprocessing]
    clean --> tfidf[TF-IDF vectorizer]
    tfidf --> nb[Multinomial Naive Bayes]
    tfidf --> lr[Logistic Regression]
    nb --> compare[Evaluate and select best model]
    lr --> compare
    nb -. parameters, metrics, model artifacts .-> mlflow[Local MLflow tracking]
    lr -. parameters, metrics, model artifacts .-> mlflow
    compare --> artifacts[model.pkl and vectorizer.pkl]

    user[User message] --> flask[Flask app.py]
    artifacts --> flask
    flask --> preprocess[clean_text and TF-IDF transform]
    preprocess --> predict[Prediction and confidence]
    predict --> user
```

The CI/CD workflow runs linting and tests, then builds the Docker image. On pushes to `main`, it publishes `latest` and commit-specific tags to GHCR and calls the Render deploy hook.

```mermaid
flowchart LR
    change[Push or pull request] --> ci[GitHub Actions: lint and test]
    ci --> build[Build Docker image]
    build -->|Push to main only| ghcr[Publish image to GHCR]
    ghcr -->|After successful publish| render[Trigger Render deploy hook]
```

## Project structure

```text
.
├── app.py                  # Flask web application
├── cleaning.py             # Shared text preprocessing
├── train_model.py          # Train, evaluate, and log both models
├── spam.csv                # SMS dataset used for training and quality tests
├── model/
│   ├── model.pkl           # Saved classifier
│   ├── vectorizer.pkl      # Fitted TF-IDF vectorizer
│   └── model_info.txt      # Selected model and accuracy
├── templates/
│   └── index.html          # Web interface
├── testing/                # Pytest tests
├── requirements.txt        # Runtime dependencies
├── dev_req.txt             # Development dependencies
├── Dockerfile
└── .github/workflows/
    └── ci.yaml             # CI, GHCR publishing, and Render deployment
```

## Run locally

Run these commands from the project root in PowerShell. Python 3.10 is the version used by the Docker image and CI workflow.

```powershell
py -3.10 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The saved model files in `model/` are loaded when the app starts. The app uses Flask's development server when run this way; use the Docker/Gunicorn setup for deployment.

### Train and compare the models

Training requires the development dependencies, including MLflow:

```powershell
python -m pip install -r dev_req.txt
python train_model.py
```

The script writes the selected model and vectorizer to `model/` and logs the two training runs to the local `mlflow.db` tracking database. To open the MLflow UI, start it from the project root in a separate terminal:

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Then open [http://127.0.0.1:5001](http://127.0.0.1:5001), select the **Spam SMS Classifier** experiment, and compare the runs.

## Test and lint

Install the runtime and development tools, then download the NLTK stopwords required by preprocessing:

```powershell
python -m pip install -r requirements.txt -r dev_req.txt ruff
python -m nltk.downloader stopwords
```

Run the same lint and test commands used by CI:

```powershell
python -m ruff check app.py cleaning.py train_model.py testing
python -m pytest -v
```

## Build and run with Docker

Start Docker Desktop, then run these commands from the project root:

```powershell
docker build -t spam-sms-classifier:local .
docker run --rm -p 5000:5000 spam-sms-classifier:local
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The container serves the app with Gunicorn and uses the model files included in the Docker image.

## Deploy with GitHub Actions and Render

The workflow in `.github/workflows/ci.yaml`:

1. Runs Ruff and pytest on pushes and pull requests.
2. Builds the Docker image after tests pass.
3. On pushes to `main` only, publishes these image tags:
   - `ghcr.io/purvasalunk1344/spam-sms-classifier:latest`
   - `ghcr.io/purvasalunk1344/spam-sms-classifier:<commit-sha>`
4. After the publish job succeeds on `main`, sends a POST request to the Render deploy hook.

To enable deployment, add a GitHub Actions repository secret named `RENDER_DEPLOY_HOOK` containing the Render deploy-hook URL. Configure the Render service to use the GHCR image above and ensure Render can access the package if it is private. The workflow does not contain the hook URL or other credentials.
