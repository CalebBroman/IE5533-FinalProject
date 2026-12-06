import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import sklearn
    import pandas as pd
    import plotnine as p9
    import matplotlib.pyplot as plt

    return pd, sklearn


@app.cell
def _(pd, sklearn):
    strokeData = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
    features = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type", 
                "avg_glucose_level", "bmi", "smoking_status"]

    trainStrokes, testStrokes = sklearn.model_selection.train_test_split(
        strokeData, test_size=0.2, train_size=0.8, stratify=strokeData["stroke"])

    ytrain = trainStrokes["stroke"]
    Xtrain = trainStrokes[features]

    ytest = testStrokes["stroke"]
    Xtest = testStrokes[features]
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
