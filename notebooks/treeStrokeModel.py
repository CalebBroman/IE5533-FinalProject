import marimo

__generated_with = "0.25.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Set-up
    """)
    return


@app.cell
def _():
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
    from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
    from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, recall_score, precision_score, f1_score

    df = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
    df = df[df['gender'] != 'Other'].reset_index(drop=True)
    np.random.seed(55332026)
    return (
        DecisionTreeClassifier,
        StratifiedKFold,
        confusion_matrix,
        cross_val_score,
        df,
        export_text,
        f1_score,
        np,
        pd,
        plot_tree,
        plt,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
        train_test_split,
    )


@app.cell
def _():
    COST_FN = 0.20 * 44929
    COST_ENROLL = 438
    return COST_ENROLL, COST_FN


@app.cell
def _(df, pd):
    categorical = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
    X = pd.get_dummies(df.drop(columns=['id', 'stroke']), columns=categorical, drop_first=True, dtype=int)
    y = df['stroke']
    print(X.columns.tolist())
    return X, y


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Train/validation/test split
    * 60/20/20 split
    * Same seed as the baseline models
    * Missing BMI is filled with the training-set median, as detailed in project report
    """)
    return


@app.cell
def _(X, train_test_split, y):
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.20, random_state=55332026, stratify=y)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=55332026, stratify=y_temp)

    bmi_median = X_train['bmi'].median()
    X_train = X_train.fillna({'bmi': bmi_median})
    X_val = X_val.fillna({'bmi': bmi_median})
    X_test = X_test.fillna({'bmi': bmi_median})

    print(len(y_train), len(y_val), len(y_test))
    print(y_train.mean(), y_val.mean(), y_test.mean())
    return X_test, X_train, X_val, y_test, y_train, y_val


@app.cell
def _(
    COST_ENROLL,
    COST_FN,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
):
    def evaluate(y_true, y_pred, y_prob):
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = fn * COST_FN + (tp + fp) * COST_ENROLL
        return {
            'Strokes missed': fn,
            'Strokes missed (% of strokes)': round(100 * fn / (fn + tp), 2) if (fn + tp) else 0.0,
            'Patients enrolled': tp + fp,
            'Total cost ($)': round(float(cost), 2),
            'Cost per patient ($)': round(float(cost) / len(y_true), 2),
            'AUC': round(roc_auc_score(y_true, y_prob), 4),
            'Recall': round(recall_score(y_true, y_pred, zero_division=0), 4),
            'Precision': round(precision_score(y_true, y_pred, zero_division=0), 4),
            'F1': round(f1_score(y_true, y_pred, zero_division=0), 4),
        }

    return (evaluate,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Full (unpruned) tree
    """)
    return


@app.cell
def _(DecisionTreeClassifier, X_train, X_val, roc_auc_score, y_train, y_val):
    tree_full = DecisionTreeClassifier(random_state=55332026)
    tree_full.fit(X_train, y_train)

    print(roc_auc_score(y_train, tree_full.predict_proba(X_train)[:, 1]))
    print(roc_auc_score(y_val, tree_full.predict_proba(X_val)[:, 1]))
    print(tree_full.get_n_leaves())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Tuning ccp_alpha with cross-validation
    * 5-fold stratified CV on the training set
    * Scored on AUC
    * Try both gini and entropy with and without class weights
    """)
    return


@app.cell
def _(
    DecisionTreeClassifier,
    StratifiedKFold,
    X_train,
    cross_val_score,
    np,
    pd,
    roc_auc_score,
    y_train,
):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=55332026)
    alpha_grid = np.round(np.arange(0, 0.03 + 0.00025, 0.00025), 5)
    settings = [('gini', None), ('entropy', None), ('gini', 'balanced'), ('entropy', 'balanced')]
    cv_curves = {}
    rows = []
    for _crit, _cw in settings:
        _cv_scores = []
        for a in alpha_grid:
            tree = DecisionTreeClassifier(ccp_alpha=a, criterion=_crit, class_weight=_cw, random_state=55332026)
            _cv_scores.append(cross_val_score(tree, X_train, y_train, cv=cv, scoring='roc_auc').mean())
        _cv_scores = np.array(_cv_scores)
        cv_curves[_crit, _cw] = _cv_scores
        a_best = alpha_grid[np.argmax(_cv_scores)]
        tree = DecisionTreeClassifier(ccp_alpha=a_best, criterion=_crit, class_weight=_cw, random_state=55332026)
        tree.fit(X_train, y_train)
        rows.append([_crit, str(_cw), a_best, tree.get_n_leaves(), roc_auc_score(y_train, tree.predict_proba(X_train)[:, 1]), _cv_scores.max()])
    results = pd.DataFrame(rows, columns=['Criterion', 'Class weight', 'Best ccp_alpha', 'Leaves', 'Train AUC', 'CV AUC'])
    print(results)
    return alpha_grid, cv_curves, results


@app.cell
def _(alpha_grid, cv_curves, plt):
    plt.figure(figsize=(8, 5))
    for (_crit, _cw), _cv_scores in cv_curves.items():
        plt.plot(alpha_grid, _cv_scores, marker='o', markersize=3, label=f'{_crit}, class_weight={_cw}')
    plt.xlabel('ccp_alpha')
    plt.ylabel('Mean CV AUC')
    plt.legend()
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Best tree
    """)
    return


@app.cell
def _(DecisionTreeClassifier, X_train, results, y_train):
    best = results.loc[results['CV AUC'].idxmax()]
    best_crit = best['Criterion']
    best_cw = None if best['Class weight'] == 'None' else best['Class weight']
    best_alpha = best['Best ccp_alpha']
    print(best_crit, best_cw, best_alpha)
    print(best['CV AUC'])

    tree_best = DecisionTreeClassifier(ccp_alpha=best_alpha, criterion=best_crit, class_weight=best_cw, random_state=55332026)
    tree_best.fit(X_train, y_train)
    return (tree_best,)


@app.cell
def _(X, plot_tree, plt, tree_best):
    fig, ax = plt.subplots(figsize=(20, 18))
    nodes = plot_tree(tree_best, feature_names=X.columns, class_names=['No stroke', 'Stroke'], filled=True, rounded=True, precision=4, fontsize=11, ax=ax)

    for node in nodes:
        if node.arrow_patch is None or node.xy == nodes[0].xy:
            continue
        mid = ((node.xy[0] + node.xyann[0]) / 2, (node.xy[1] + node.xyann[1]) / 2)
        if node.xyann[0] < node.xy[0]:
            ax.annotate('True  ', mid, xycoords=node.xycoords, ha='right', va='center', fontsize=11)
        else:
            ax.annotate('  False', mid, xycoords=node.xycoords, ha='left', va='center', fontsize=11)
    plt.show()
    return


@app.cell
def _(X, export_text, pd, tree_best):
    print(export_text(tree_best, feature_names=list(X.columns), decimals=4, show_weights=True))
    print(pd.Series(tree_best.feature_importances_, index=X.columns).sort_values(ascending=False))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Choosing the enrollment threshold
    A patient is enrolled if their predicted stroke probability is at or above the threshold. We pick the threshold with the lowest total cost on the validation set.
    """)
    return


@app.cell
def _(
    COST_ENROLL,
    COST_FN,
    X_test,
    X_train,
    X_val,
    evaluate,
    np,
    plt,
    tree_best,
    y_val,
):
    train_probs = tree_best.predict_proba(X_train)[:, 1]
    val_probs = tree_best.predict_proba(X_val)[:, 1]
    test_probs = tree_best.predict_proba(X_test)[:, 1]

    thresholds = np.round(np.arange(0, 1 + 0.005, 0.005), 3)
    val_costs = np.array([evaluate(y_val, (val_probs >= t).astype(int), val_probs)['Total cost ($)'] for t in thresholds])

    best_threshold = thresholds[np.argmin(val_costs)]
    print(best_threshold)
    print(val_costs.min())

    plt.figure(figsize=(8, 5))
    plt.plot(thresholds, val_costs, marker='o', markersize=3)
    plt.axvline(best_threshold, color='darkorange', linestyle='--', label=f'Best threshold = {best_threshold}')
    plt.axhline(len(y_val) * COST_ENROLL, color='gray', linestyle=':', label='Enroll everyone')
    plt.axhline(y_val.sum() * COST_FN, color='black', linestyle=':', label='Enroll nobody')
    plt.xlabel('Threshold')
    plt.ylabel('Total cost on validation set ($)')
    plt.legend()
    plt.show()
    return best_threshold, test_probs, train_probs, val_probs


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Evaluation
    """)
    return


@app.cell
def _(
    best_threshold,
    evaluate,
    pd,
    test_probs,
    train_probs,
    val_probs,
    y_test,
    y_train,
    y_val,
):
    sets = {'Train': (y_train, train_probs), 'Validation': (y_val, val_probs), 'Test': (y_test, test_probs)}

    print(pd.DataFrame({name: evaluate(y_s, (p >= best_threshold).astype(int), p) for name, (y_s, p) in sets.items()}, dtype=object))
    return


@app.cell
def _(plt, roc_auc_score, roc_curve, test_probs, y_test):
    tree_fpr, tree_tpr, _ = roc_curve(y_test, test_probs)
    tree_auc = roc_auc_score(y_test, test_probs)

    plt.figure(figsize=(8, 6))
    plt.plot(tree_fpr, tree_tpr, color='darkorange', lw=2, label=f'Tree (AUC = {tree_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc="lower right")
    plt.show()
    return


if __name__ == "__main__":
    app.run()
