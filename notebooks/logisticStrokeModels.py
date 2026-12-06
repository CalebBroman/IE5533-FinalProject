import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import sklearn
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import pandas as pd
    import plotnine as p9
    import matplotlib.pyplot as plt

    return np, pd, sklearn, smf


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
    return Xtrain, trainStrokes, ytrain


@app.cell
def _(smf, trainStrokes):
    #full logistic model
    formula_all = "stroke ~ C(gender) + age + hypertension + heart_disease + C(ever_married) + C(work_type) + C(Residence_type) + avg_glucose_level + bmi + C(smoking_status)"

    logitModelFull = smf.logit(formula=formula_all, data=trainStrokes).fit()
    print(logitModelFull.summary())
    return (logitModelFull,)


@app.cell
def _(Xtrain, logitModelFull, np, sklearn, ytrain):
    #logistic model confusion matrix
    trainStrokePred = logitModelFull.predict(Xtrain)

    n = 4088
    bestacc = 0
    bestthre = 0

    for i in np.arange(0,1.01,0.01):
        confmat = sklearn.metrics.confusion_matrix(ytrain, trainStrokePred >= i)
        accuracy = (confmat[0,0] + confmat[1,1])/n
        if accuracy > bestacc:
            bestacc = accuracy
            bestthre = i
            bestconfmat = confmat


    print(bestacc)
    print(bestthre)
    print(bestconfmat)
    return


@app.cell
def _():
    #ROC curve

    return


if __name__ == "__main__":
    app.run()
