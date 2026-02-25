# The data set used in this example is from http://archive.ics.uci.edu/ml/datasets/Wine+Quality
# P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis.
# Modeling wine preferences by data mining from physicochemical properties. In Decision Support Systems, Elsevier, 47(4):547-553, 2009.

import os
import warnings
import sys

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# Importing 5 different models
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR

from urllib.parse import urlparse
import mlflow
import mlflow.sklearn

import logging

logging.basicConfig(level=logging.WARN)
logger = logging.getLogger(__name__)


def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # Read the wine-quality csv file from the URL
    csv_url = (
        "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    )
    try:
        data = pd.read_csv(csv_url, sep=";")
    except Exception as e:
        logger.exception(
            "Unable to download training & test CSV, check your internet connection. Error: %s", e
        )

    # Split the data into training and test sets. (0.75, 0.25) split.
    train, test = train_test_split(data)

    # The predicted column is "quality" which is a scalar from [3, 9]
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train[["quality"]]
    test_y = test[["quality"]]

    # Arguments for ElasticNet (kept for backward compatibility)
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    # Define a dictionary of 5 different models
    models = {
        "ElasticNet": ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "GradientBoosting": GradientBoostingRegressor(random_state=42),
        "SVR": SVR(kernel='rbf')
    }

    print(f"Starting training for {len(models)} models...\n")

    for model_name, model in models.items():
        with mlflow.start_run(run_name=model_name):
            print(f"Training: {model_name}...")
            
            # Fit model
            model.fit(train_x, train_y.values.ravel())

            # Predict
            predicted_qualities = model.predict(test_x)

            # Evaluate
            (rmse, mae, r2) = eval_metrics(test_y, predicted_qualities)

            # Print results to console
            print(f"  RMSE: {rmse}")
            print(f"  MAE: {mae}")
            print(f"  R2: {r2}")
            print("-" * 30)

            # Log parameters (Custom based on model type)
            mlflow.log_param("model_name", model_name)
            
            if model_name == "ElasticNet":
                mlflow.log_param("alpha", alpha)
                mlflow.log_param("l1_ratio", l1_ratio)
            elif model_name == "RandomForest":
                mlflow.log_param("n_estimators", 100)
            
            # Log metrics
            mlflow.log_metric("rmse", rmse)
            mlflow.log_metric("r2", r2)
            mlflow.log_metric("mae", mae)

            # --- REMOTE SERVER CONFIGURATION ---
            # NOTE: Commented out to ensure it works locally (127.0.0.1) for your demo.
            # If you have a specific remote server, uncomment lines below.
            
            # remote_server_uri = "http://ec2-54-147-36-34.compute-1.amazonaws.com:5000/"
            # mlflow.set_tracking_uri(remote_server_uri)

            tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

            # Model registry does not work with file store
            if tracking_url_type_store != "file":
                mlflow.sklearn.log_model(model, "model", registered_model_name=f"{model_name}WineModel")
            else:
                mlflow.sklearn.log_model(model, "model")