# Heart Disease Prediction — Machine Learning Pipeline

A classification project that predicts the presence of heart disease in a patient using clinical and demographic features. The notebook covers exploratory data analysis, baseline modeling, advanced boosting with hyperparameter tuning, and feature selection to find the best-performing, most efficient model.

## 📂 Dataset

- **Source:** [Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) (Kaggle)
- **Target column:** `target` — 1 (heart disease present) / 0 (no heart disease)
- **Features include:** age, sex, chest pain type (`cp`), resting blood pressure (`trestbps`), cholesterol (`chol`), fasting blood sugar (`fbs`), resting ECG (`restecg`), max heart rate (`thalach`), exercise-induced angina (`exang`), ST depression (`oldpeak`), slope, number of major vessels (`ca`), and thalassemia (`thal`)

## 🧭 Workflow

### 1. Exploratory Data Analysis (EDA)
- Load dataset and inspect shape, structure, and summary statistics (`info()`, `describe()`)
- Check and remove duplicate rows
- Check for missing values
- Analyze target class distribution (balance check)
- Visualize target distribution and categorical feature counts with count plots

### 2. Baseline Model — Logistic Regression
- Split data into train/test sets (80/20, stratified)
- Scale features with `StandardScaler`
- Train a `LogisticRegression` classifier
- Evaluate with accuracy, confusion matrix, and classification report

### 3. Advanced Model — XGBoost
- Train an `XGBClassifier` (300 estimators, learning rate 0.05, max depth 3, subsampling)
- Evaluate with accuracy, confusion matrix, classification report, and ROC-AUC

### 4. Hyperparameter Tuning
- `GridSearchCV` over `n_estimators`, `max_depth`, `learning_rate`, `subsample`, and `colsample_bytree` (5-fold CV)
- 10-fold cross-validation to estimate stable generalization accuracy

### 5. Feature Selection (Chi-Square)
- Rank all features by Chi-Square score against the target
- Select the top 8 most informative features: `age`, `cp`, `trestbps`, `chol`, `thalach`, `exang`, `oldpeak`, `ca`
- Retrain Logistic Regression on the reduced feature set to compare performance vs. the full feature set

> **Note:** based on experimentation in the notebook, Logistic Regression on the small dataset performed best without XGBoost, using the Chi-Square–selected feature subset.

## 🛠️ Tech Stack

| Category | Libraries |
|---|---|
| Data handling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Preprocessing | `scikit-learn` (`StandardScaler`, `train_test_split`) |
| Modeling | `scikit-learn` (`LogisticRegression`), `xgboost` (`XGBClassifier`) |
| Model selection | `GridSearchCV`, `cross_val_score` |
| Feature selection | `scikit-learn` (`SelectKBest`, `chi2`) |
| Evaluation | `accuracy_score`, `classification_report`, `confusion_matrix`, `roc_auc_score` |

## ▶️ How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy seaborn matplotlib scikit-learn xgboost
   ```
2. Place `heart.csv` at the path expected in the notebook, or update the file path if running outside Kaggle.
3. Run cells in order:
   - EDA cells first (data cleaning, visualization)
   - Baseline Logistic Regression
   - XGBoost training, tuning, and cross-validation
   - Chi-Square feature selection and final retrained model

## 📊 Results

The notebook reports accuracy, confusion matrix, and classification report for both Logistic Regression and XGBoost, plus cross-validated accuracy for XGBoost and a ranked Chi-Square feature importance table. See notebook outputs for exact metric values from your run.

## ✍️ Author

**Hassam Afzal**
BS Software Engineering, University of Lahore
