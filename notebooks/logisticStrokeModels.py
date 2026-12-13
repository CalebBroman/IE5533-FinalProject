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
    from matplotlib.collections import LineCollection
    import matplotlib.pyplot as plt

    return LineCollection, np, pd, plt, sklearn, smf


@app.cell
def _(np, pd):
    #Data Preperation
    strokeData = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
    features = ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type", 
                "avg_glucose_level", "bmi", "smoking_status"]

    strokeData = strokeData[strokeData["gender"] != "Other"]

    strokeData.loc[pd.isna(strokeData["bmi"]), "bmi"] = np.median(strokeData.loc[~pd.isna(strokeData["bmi"])]["bmi"])
    return features, strokeData


@app.cell
def _(features, sklearn, strokeData):
    #Data Split
    trainStrokes, testStrokes = sklearn.model_selection.train_test_split(
        strokeData, test_size=0.2, train_size=0.8, stratify=strokeData["stroke"], random_state=55332026)

    ytrain = trainStrokes["stroke"]
    Xtrain = trainStrokes[features]

    ytest = testStrokes["stroke"]
    Xtest = testStrokes[features]
    return Xtest, Xtrain, trainStrokes, ytest, ytrain


@app.cell
def _(smf, trainStrokes):
    #full logistic model
    formula_all = "stroke ~ C(gender) + age + hypertension + heart_disease + C(ever_married) + C(work_type) + C(Residence_type) + avg_glucose_level + bmi + C(smoking_status)"

    logitModelFull = smf.logit(formula=formula_all, data=trainStrokes).fit()
    print(logitModelFull.summary())
    return (logitModelFull,)


@app.cell
def _(Xtrain, logitModelFull, np, sklearn, ytrain):
    #logistic model confusion matrix with training data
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
def _(LineCollection, Xtest, logitModelFull, np, plt, sklearn, ytest):
    #ROC curve
    testStrokePred = logitModelFull.predict(Xtest)
    fpr_lg, tpr_lg, roc_thresholds_lg = sklearn.metrics.roc_curve(ytest, testStrokePred)

    fig, ax = plt.subplots(figsize=(10, 5))

    points = np.array([fpr_lg, tpr_lg]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    lc = LineCollection(segments, linewidth=1.5, cmap='magma')
    lc.set_array(np.clip(roc_thresholds_lg, 0, 1))
    ax.add_collection(lc)
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05))
    ax.set_title("ROC Curve (Logit)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    cb = fig.colorbar(lc, ax=ax)
    cb.set_label("Threshold")
    ax.annotate("1", xy=(0.005, 0.005), fontsize=12)
    ax.annotate("0", xy=(0.985, 0.95), fontsize=12)
    plt.tight_layout()
    plt.show()

    auc_lg = sklearn.metrics.roc_auc_score(ytest, testStrokePred)
    print(f"AUC (test)= {auc_lg:.2f}")
    return (testStrokePred,)


@app.cell
def _(np, sklearn, testStrokePred, ytest):
    #Considering threshold p = 0.049

    costmat = np.matrix([[0,438],[8986,438]])

    costconfmat = sklearn.metrics.confusion_matrix(ytest, testStrokePred >= 0.049)

    print(costconfmat)
    print(np.sum(np.multiply(costmat, costconfmat)))
    return


@app.cell
def _():
    r = 42/(42+247)
    p = 42/(42+8)

    2/(1/p + 1/r)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
