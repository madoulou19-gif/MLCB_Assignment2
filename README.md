# Heart Disease Classification - Assignment 2

## Project Overview
This project implements a binary classification pipeline to predict the presence of heart disease. The core of the project is a custom Repeated Nested Cross-Validation (rnCV) framework implemented using Object-Oriented Programming (OOP) to strictly prevent data leakage and rigorously evaluate model performance.

## Key Technologies & Methods
* **Machine Learning:** Scikit-Learn (Logistic Regression, Random Forest, etc.), CatBoost, XGBoost, LightGBM
* **Hyperparameter Tuning:** Optuna
* **Feature Selection:** Model-agnostic mutual information
* **Model Interpretation:** SHAP

## System Requirements
- **OS:** Windows Subsystem for Linux (WSL2) - Ubuntu
- **Python:** Version 3.13.9

## Installation
1. Create the virtual environment:
   `python3 -m venv mlcb2`
2. Activate the environment:
   `source mlcb2/bin/activate`
3. Install dependencies:
   `pip install -r requirements.txt`

## Repository Structure
- `notebooks/`: Contains all the analytical workflows in distinct notebooks
- `src/`: Contains `nested_cv.py`, which houses the custom RepeatedNestedCV class and core pipeline logic
- `data/`: Intended for the `students_dataset.csv` (Ignored by Git to protect raw data)
- `models/`: Stores `final_heart_disease_model.pkl`, the serialized final production model for deployment
- `figures/`: Stores generated plots from the analysis

## Data Attribution
The dataset used is the UCI Heart Disease Dataset (Cleveland subset) containing 242 records and 14 attributes.