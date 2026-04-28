# Text Summarizer

An end-to-end text summarization project built with Hugging Face Transformers, FastAPI, and a small training pipeline structure for data ingestion, transformation, training, and evaluation.

This project is organized as a learning-oriented ML pipeline that downloads the SAMSum dialogue summarization dataset, prepares it for Pegasus, trains a summarization model, evaluates it with ROUGE, and exposes a simple API for training and prediction.

## Features

- Data ingestion from a public dataset zip
- Dataset transformation for sequence-to-sequence summarization
- Model training with `google/pegasus-cnn_dailymail`
- ROUGE-based evaluation
- FastAPI endpoints for triggering training and prediction
- Config-driven pipeline using `config.yaml` and `params.yaml`

## Project Structure

```text
textsummarizer/
|-- app.py
|-- main.py
|-- params.yaml
|-- requirements.txt
|-- setup.py
|-- Dockerfile
|-- config/
|   `-- config.yaml
|-- research/
|   |-- 1_data_ingestion.ipynb
|   |-- 2_data_transformation.ipynb
|   |-- 3_model_trainer.ipynb
|   |-- 4_model_evaluation.ipynb
|   |-- research.ipynb
|   `-- textsummarizer.ipynb
`-- src/
    `-- textSummarizer/
        |-- components/
        |-- config/
        |-- constants/
        |-- entity/
        |-- logging/
        |-- pipeline/
        `-- utils/
```

## How It Works

### Training pipeline

The training pipeline is orchestrated through [`main.py`](/d:/MLOps/Project-03/textsummarizer/main.py) and runs these stages in order:

1. Data ingestion
2. Data transformation
3. Model training
4. Model evaluation

### API layer

[`app.py`](/d:/MLOps/Project-03/textsummarizer/app.py) exposes:

- `GET /docs` for the Swagger UI
- `GET /train` to trigger the training pipeline
- `POST /predict` to summarize input text

### Configuration

- [`config/config.yaml`](/d:/MLOps/Project-03/textsummarizer/config/config.yaml) stores paths, source URL, and model checkpoint names
- [`params.yaml`](/d:/MLOps/Project-03/textsummarizer/params.yaml) stores training arguments like epochs, warmup, batch size, and logging frequency

## Requirements

The project currently depends on:

- `transformers`
- `datasets`
- `evaluate`
- `torch`
- `fastapi`
- `uvicorn`
- `python-box`
- `ensure`
- `PyYAML`
- and supporting utilities listed in [`requirements.txt`](/d:/MLOps/Project-03/textsummarizer/requirements.txt)

## Setup

### 1. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

## Run the Project

### Run the training pipeline

```powershell
python main.py
```

This will:

- download the summarization dataset
- transform it into tokenized features
- train the Pegasus model
- compute ROUGE metrics
- write artifacts under the `artifacts/` directory

### Run the FastAPI app

```powershell
python app.py
```

The app runs on:

```text
http://127.0.0.1:8080
```

Interactive docs:

```text
http://127.0.0.1:8080/docs
```

## API Usage

### Trigger training

```http
GET /train
```

### Predict a summary

```http
POST /predict
```

Example with Swagger UI is the easiest path because the route in the current app is minimal.

## Artifacts Generated

After training, you can expect outputs under `artifacts/`, such as:

- downloaded dataset files
- transformed dataset
- trained Pegasus model
- tokenizer files
- evaluation metrics CSV

These should not be committed to Git.

## Notes and Limitations

- Internet access is needed for the dataset download and Hugging Face model download.
- No API key is required for the current training pipeline.
- Training can be slow on CPU; GPU is preferred.
- The current API is simple and mainly intended for local experimentation.
- `Dockerfile` is provided as a minimal starter, not a production deployment setup.

## Recommended Git Ignore

The project should ignore at least:

```gitignore
.venv/
venv/
artifacts/
logs/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
.env
.env.*
```

## Next Improvements

Good next improvements for this project would be:

- add request validation to the FastAPI `/predict` route
- complete packaging metadata in `setup.py`
- improve `Dockerfile` for reproducible deployment
- add unit tests for configuration and pipeline stages
- add a sample request body for prediction
- add model/card and dataset details in the API docs

## License

This project includes a [`LICENSE`](/d:/MLOps/Project-03/textsummarizer/LICENSE) file in the repo root.
