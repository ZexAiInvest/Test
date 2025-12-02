# Predictive Churn Model for SaaS

This project aims to build a predictive churn model for a SaaS company with 200k users and an 18% churn rate. The goal is to reduce churn by 20% in Q1 by creating predictive alerts for retention campaigns.

## Project Structure

- `data/`: Stores the raw and processed data.
- `notebooks/`: Contains Jupyter notebooks for exploratory data analysis and other analyses.
- `src/`: Contains the source code for the project.
- `tests/`: Contains the tests for the project.

## Getting Started

### Prerequisites

- Python 3.12
- Docker (optional, for running the API)

### Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    ```
2.  Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

### Running the Scripts

The scripts should be run in the following order:

1.  **Generate Data:**
    ```bash
    python src/generate_data.py
    ```
2.  **Feature Engineering:**
    ```bash
    python src/feature_engineering.py
    ```
3.  **Train Model:**
    ```bash
    python src/train_model.py
    ```
4.  **Run Analysis:**
    ```bash
    python src/analysis.py
    ```
5.  **Run Tests:**
    ```bash
    PYTHONPATH=. pytest tests/
    ```

### Running the API

The API can be run using Docker:

1.  **Build the Docker image:**
    ```bash
    docker build -t churn-prediction-api .
    ```
2.  **Run the Docker container:**
    ```bash
    docker run -p 80:80 churn-prediction-api
    ```

The API will be available at `http://localhost:80`.
