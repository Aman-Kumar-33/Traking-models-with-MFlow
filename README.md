# MLflow Multi-Model Tracking Demonstration

This project provides a practical example of building an end-to-end experiment tracking workflow using MLflow. It trains and evaluates five different machine learning regression models on the UCI Wine Quality dataset while logging their hyperparameters, evaluation metrics, and trained model artifacts for comparison.

The objective of this implementation is to demonstrate how multiple models can be trained within a single script and tracked in a structured and reproducible way using MLflow, without relying on heavy environment managers such as Conda. The entire setup runs inside a standard Python virtual environment.

The training pipeline includes the following models: ElasticNet, Random Forest Regressor, Decision Tree Regressor, Gradient Boosting Regressor, and Support Vector Regressor (SVR). Each model is executed as a separate MLflow run, allowing independent tracking of parameters and performance metrics.

For every model, MLflow logs hyperparameters such as alpha, l1_ratio, n_estimators, max_depth, and kernel depending on the algorithm being trained. It also records evaluation metrics including RMSE (Root Mean Squared Error), MAE (Mean Absolute Error), and R2 Score. In addition, the trained model itself is stored as an artifact so that it can be downloaded or reused later.

To run this project locally, ensure that Python 3.8 or higher is installed on your system. Git is optional but recommended if you plan to clone the repository.

To begin setup, clone the repository and navigate into the project directory using the following commands:

git clone https://github.com/entbappy/MLflow-Basic-Demo.git
cd MLflow-Basic-Demo

Next, create a virtual environment.

On Windows:

python -m venv mlflow_env

On macOS or Linux:

python3 -m venv mlflow_env

After creating the environment, activate it.

On Windows:

mlflow_env\Scripts\activate

On macOS or Linux:

source mlflow_env/bin/activate

Once the virtual environment is active, install the required dependencies:

pip install pandas numpy scikit-learn mlflow

After installation is complete, run the experiment script:

python example.py

This command will sequentially train all five models, evaluate their performance, log parameters and metrics to MLflow, and store the trained models inside the local tracking directory.

To visualize and compare the experiment runs, start the MLflow UI server:

mlflow ui

Then open your web browser and navigate to:

http://127.0.0.1:5000

The dashboard allows you to compare model runs, inspect parameters, review metrics, and download model artifacts.

If you encounter a blank or dark screen when opening the MLflow UI, this is commonly caused by locked database files or browser caching issues. To resolve this, stop the MLflow server using Ctrl + C, delete the mlruns folder and the mlflow.db file from your project directory, then rerun:

python example.py

After that, start the UI again with:

mlflow ui

If the page still appears blank, try accessing http://localhost:5000 instead of 127.0.0.1, or perform a hard browser refresh using Ctrl + F5 on Windows or Cmd + Shift + R on macOS.

This project serves as a foundational template for experiment tracking, reproducible machine learning workflows, and structured model comparison using MLflow.
