# Chronic Kidney Disease Prediction

A machine-learning project that predicts whether a patient has chronic kidney disease (CKD) from routine clinical and laboratory measurements. It covers the full workflow: data cleaning, exploratory analysis, preprocessing, model comparison and a Streamlit app for making predictions and exploring your own datasets.

> **Disclaimer:** This is an educational project. It is not a medical device and must not be used for diagnosis or treatment decisions.

## Highlights

- Cleaning and validation pipeline for the UCI CKD dataset (inconsistent labels, missing-value markers, range checks)
- Leakage-safe preprocessing: the split happens first, and imputation, scaling, encoding and feature selection are fitted on the training set only
- Five classifiers compared with stratified 5-fold cross-validation; the best one is evaluated once on a held-out test set
- Streamlit app with a prediction form and a general-purpose CSV data explorer
- Reusable modules in `src/` for preprocessing, modeling and visualization

## Dataset

The project uses the [Chronic Kidney Disease dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) from the UCI Machine Learning Repository (ID 336), downloaded with `ucimlrepo`.

| Property | Value |
| --- | --- |
| Records | 400 |
| Input features | 24 (11 continuous, 3 ordinal, 10 categorical) |
| Target | `class`: `ckd` (250, 62.5%) or `notckd` (150, 37.5%) |
| Missing cells | 1,012 (10.1% of all cells) |

Missing values are highest in `rbc` (38%), `rbcc` (33%) and `wbcc` (27%). Outliers are flagged with the IQR rule but kept in the data.

## Project Structure

```
ckd-prediction-ml/
├── app/
│   └── app.py                      # Streamlit app
├── data/
│   ├── raw/                        # Original dataset as downloaded
│   └── processed/                  # Cleaned data, train/test splits, reports, fitted preprocessing pipeline
├── docs/
│   └── CKD_EDA_Report.docx         # Data cleaning and EDA report
├── models/
│   └── ckd_model.joblib            # Trained model, preprocessing pipeline and evaluation results
├── notebooks/
│   ├── 00_data_understanding.ipynb
│   ├── 01_data_cleaning_EDA.ipynb
│   ├── 02_visualization_preprocessing.ipynb
│   └── 03_modeling_evaluation.ipynb
├── src/
│   ├── preprocessing.py            # Preprocessing pipeline builder and data preparation
│   ├── modeling.py                 # Classifiers, cross-validation and evaluation helpers
│   └── visualization.py            # Chart helpers used by the app
├── requirements.txt
└── README.md
```

## Methodology

| Step | Notebook | What happens |
| --- | --- | --- |
| 1. Data understanding | `00` | Download the dataset, inspect shape, types, missing values and suspicious values |
| 2. Cleaning and EDA | `01` | Normalize text labels, standardize missing markers, validate categories and ranges, check duplicates, flag outliers, export reports |
| 3. Visualization and preprocessing | `02` | Plot distributions and relationships, stratified 80/20 split, median / most-frequent imputation, standard scaling, one-hot encoding, `SelectKBest` (ANOVA F-test, k = 10) |
| 4. Modeling and evaluation | `03` | Compare models with stratified 5-fold CV, evaluate the winner on the test set, save the model |

**Models compared:** Logistic Regression, Linear SVM, K-Nearest Neighbors, Random Forest and XGBoost.

**Features used by the final model.** After feature selection the model uses 8 of the 24 original inputs:

| Input | Meaning |
| --- | --- |
| `sod` | Sodium |
| `hemo` | Hemoglobin |
| `pcv` | Packed cell volume |
| `rbcc` | Red blood cell count |
| `sg` | Specific gravity (urine) |
| `al` | Albumin (urine) |
| `htn` | Hypertension (yes / no) |
| `dm` | Diabetes mellitus (yes / no) |

## Results

Cross-validation on the training set (320 rows), sorted by macro F1:

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| **Random Forest** | 0.991 ± 0.012 | **0.990 ± 0.014** |
| XGBoost | 0.984 ± 0.017 | 0.983 ± 0.018 |
| Logistic Regression | 0.975 ± 0.025 | 0.974 ± 0.027 |
| Linear SVM | 0.975 ± 0.025 | 0.974 ± 0.027 |
| K-Nearest Neighbors | 0.972 ± 0.012 | 0.970 ± 0.013 |

Held-out test set (80 rows) for the selected Random Forest:

| Metric | Score |
| --- | --- |
| Accuracy | 0.975 |
| Balanced accuracy | 0.967 |
| Macro precision | 0.981 |
| Macro recall | 0.967 |
| Macro F1 | 0.973 |

| Confusion matrix | Predicted `ckd` | Predicted `notckd` |
| --- | --- | --- |
| **Actual `ckd`** | 50 | 0 |
| **Actual `notckd`** | 2 | 28 |

All CKD cases in the test set were detected. The two errors are healthy patients flagged as CKD.

## Getting Started

### Requirements

- Python 3.11 or newer
- The packages in `requirements.txt` (NumPy, pandas, scikit-learn, XGBoost, Streamlit, Jupyter and others)

### Installation

```bash
git clone https://github.com/George1712/ckd-prediction-ml.git
cd ckd-prediction-ml

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Run the app

From the project root:

```bash
python -m streamlit run app/app.py
```

Running from the project root with `python -m` makes the `src` package importable. The app has two pages:

- **CKD Prediction:** enter the 8 model inputs and get a predicted class with a model-estimated probability.
- **Data Explorer:** upload any CSV to view a dataset overview, build charts (histogram, box plot, count plot, scatter plot, correlation heatmap, box plot by category), and run the preprocessing pipeline with configurable imputation, scaling, test split and optional feature selection. The processed train and test sets can be downloaded.

### Re-run the notebooks

The processed data and trained model are already included, so this step is optional. To reproduce everything, run the notebooks in order from the `notebooks/` folder:

```bash
jupyter notebook
```

`00` → `01` → `02` → `03`. Each notebook reads the files exported by the previous one. Notebook `00` downloads the dataset, so it needs an internet connection.

### Troubleshooting

The saved model and preprocessing pipeline were created with scikit-learn 1.7.2. Loading them with a different scikit-learn version can show warnings or fail at prediction time. If that happens, either install the matching version (`pip install scikit-learn==1.7.2`) or re-run notebooks `02` and `03` to regenerate the files in your own environment.

## Limitations

- **Small, single-source dataset.** With 400 records, the 80-row test set means one or two errors move the scores noticeably.
- **Unusually clean class separation.** Scores near 97–99% are unlikely to carry over to real screening populations, where borderline cases are common.
- **Reduced feature set.** Feature selection keeps 8 of 24 inputs, so the deployed model does not use serum creatinine or blood urea.
- **Heavy imputation on key inputs.** `rbcc`, `sod` and `pcv` are missing in 33%, 22% and 18% of the training data and are filled with the median.
- **No hyperparameter tuning** and no external validation set.

## Tech Stack

Python · pandas · NumPy · scikit-learn · XGBoost · matplotlib · seaborn · Streamlit · Jupyter · joblib · ucimlrepo

## Acknowledgements

Data: UCI Machine Learning Repository, Chronic Kidney Disease dataset (ID 336).
