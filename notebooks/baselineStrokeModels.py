import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, roc_auc_score, recall_score, precision_score

    df = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
    df.head()
    df = df[df['gender'] != 'Other'].reset_index(drop=True)
    y = df['stroke']
    return (
        confusion_matrix,
        df,
        np,
        pd,
        precision_score,
        recall_score,
        roc_auc_score,
        train_test_split,
        y,
    )


@app.cell
def _(df):
    df.head()
    return


@app.cell
def _():
    COST_FN = 0.20 * 44929
    COST_ENROLL = 438
    return COST_ENROLL, COST_FN


@app.cell
def _(train_test_split, y):
    y_temp, y_test = train_test_split(y, test_size=0.20, random_state=55332026, stratify=y)
    y_train, y_val = train_test_split(y_temp, test_size=25, random_state=55332026, stratify=y_temp)
    return y_test, y_train, y_val


@app.cell
def _(
    COST_ENROLL,
    COST_FN,
    confusion_matrix,
    np,
    precision_score,
    recall_score,
    roc_auc_score,
    y_train,
):
    def evaluate(y_true, y_pred):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = fn * COST_FN + (tp + fp) * COST_ENROLL
        return {
            'Strokes missed': fn,
            'Strokes missed (% of strokes)': round(100 * fn / (fn + tp), 2) if (fn + tp) else 0.0,
            'Patients enrolled': tp + fp,
            'Total cost ($)': round(float(cost), 2),
            'Cost per patient ($)': round(float(cost) / len(y_true), 2),
            'AUC': round(roc_auc_score(y_true, np.full(len(y_true), y_train.mean())), 4),
            'Recall': round(recall_score(y_true, y_pred, zero_division=0), 4),
            'Precision': round(precision_score(y_true, y_pred, zero_division=0), 4),
        }

    return (evaluate,)


@app.cell
def _(evaluate, np, pd, y_test, y_train, y_val):
    sets = {'Train': y_train, 'Validation': y_val, 'Test': y_test}

    print(pd.DataFrame({name: evaluate(y_s, np.zeros(len(y_s), dtype=int)) for name, y_s in sets.items()}, dtype=object))
    return (sets,)


@app.cell
def _(evaluate, np, pd, sets):
    print(pd.DataFrame({name: evaluate(y_s, np.ones(len(y_s), dtype=int)) for name, y_s in sets.items()}, dtype=object))
    return


if __name__ == "__main__":
    app.run()
