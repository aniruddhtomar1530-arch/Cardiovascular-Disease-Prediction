# Cardiovascular-Disease-Prediction
AI-Based Cardiovascular Disease Prediction Comparative ML: Decision Tree | Naive Bayes | KNN | ANN (MLP) Usage: python cardio_prediction.py --data cardio_train.csv --out .
Cardiovascular Disease Classification & Model Benchmarking Pipeline
An end-to-end machine learning pipeline for predicting cardiovascular disease (cardio) from cardio_train.csv. It handles data cleaning and domain feature engineering, generates exploratory and diagnostic plots, tunes and evaluates four classifiers using stratified cross-validation and a hold-out test split, computes feature importance, and exports the top-performing model by F1-score.

Key Pipeline Steps
Data Cleaning & Feature Engineering

Drops id and duplicate rows, converts age from days to years (365.25 days/year, rounded to 1 decimal place), and filters out implausible blood pressure (ap_hi in 70–250, ap_lo in 40–200, ap_hi > ap_lo), height (130–210 cm), and weight (35–180 kg) records.

Engineers bmi (weight / (height/100)^2), pulse_pressure (ap_hi - ap_lo), and binary gender, then filters bmi to 12–60.

Exploratory Data Analysis (EDA)

Saves a 6-panel target and clinical distribution grid (01_eda.png) and a feature correlation heatmap (02_correlation.png).

Model Tuning & Evaluation

Splits data 80/20 (stratify=y, random_state=42) and tunes four models on a 12,000-row training subsample (GridSearchCV, 3-fold CV, scoring="f1"):

Decision Tree (DecisionTreeClassifier)

Naive Bayes (StandardScaler + GaussianNB)

KNN (StandardScaler + KNeighborsClassifier)

ANN (MLP) (StandardScaler + MLPClassifier with early stopping)

Refits each tuned model on the full training set, reports 5-fold stratified cross-validation (StratifiedKFold) and hold-out test metrics (Accuracy, Precision, Recall, F1-Score, ROC-AUC, and classification reports), and saves confusion matrices (03_confusion_matrices.png), ROC curves (04_roc.png), and bar comparisons (05_model_comparison.png).

Interpretability & Model Export

Computes Decision Tree feature importances and permutation importances (on a 2,000-row sample using F1-score) for the other models (06_feature_importance.png, feature_importance.csv), plus a depth-3 tree diagram (07_tree.png).

Selects the highest F1-score model on the test set, runs a sample patient risk probability check, and saves best_model.joblib and summary.json.

Code Bug Note
Important: Before running the script in production, check the hyperparameter grid keys in specs. Several dictionary keys are missing double underscores (__), such as "clf_max_depth" instead of "clf__max_depth", "clfmin_samples_leaf" instead of "clf__min_samples_leaf", "clf_criterion" instead of "clf__criterion", "clf_n_neighbors" instead of "clf__n_neighbors", "clf_hidden_layer_sizes" instead of "clf__hidden_layer_sizes", "clfalpha" instead of "clf__alpha", and "clf_learning_rate_init" instead of "clf__learning_rate_init". In scikit-learn Pipeline + GridSearchCV, step parameters use double underscores (step__param)—fix those keys if GridSearchCV raises an invalid parameter error.
Project Structure
├── cardio_train.csv          # Input semicolon-separated dataset (default path)
├── train_cvd.py              # Main training, evaluation, and export script
├── best_model.joblib         # Saved best model + feature list
├── summary.json              # Best model name and cleaned row count
├── results_test.csv          # Hold-out test metrics and best params per model
├── results_cv.csv            # 5-fold stratified CV mean ± std metrics
├── feature_importance.csv    # Feature importance scores across models
└── figures/
    ├── 01_eda.png
    ├── 02_correlation.png
    ├── 03_confusion_matrices.png
    ├── 04_roc.png
    ├── 05_model_comparison.png
    ├── 06_feature_importance.png
    └── 07_tree.png
