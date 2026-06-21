# 🏠 California Housing Price Prediction
### End-to-End ML Pipeline | Python · Scikit-learn

A complete machine learning pipeline that predicts median house values across California districts using the classic California Housing dataset — built to understand the full ML workflow from raw data to a reusable, persisted model, not just model fitting in a notebook.

---

## 📌 Project Overview

This project takes the California Housing dataset and builds a production-style pipeline: stratified train/test splitting to avoid sampling bias, a reusable preprocessing pipeline for numerical and categorical features, model training with a Random Forest Regressor, and a saved model + pipeline that can run inference on new data without retraining.

The script is designed to run in two modes automatically — train mode the first time it runs (no saved model exists yet), and inference mode on every run after that (loads the saved model and pipeline, predicts on held-out data).

---

## 🛠️ Tools & Technologies

| Tool | Purpose |
|------|---------|
| Pandas / NumPy | Data loading and manipulation |
| Scikit-learn | Preprocessing pipeline, model training, evaluation |
| Joblib | Model and pipeline persistence |

---

## 📂 Dataset

- **Source:** California Housing dataset (`housing.csv`)
- **Target variable:** `median_house_value`
- **Features:** median income, housing age, total rooms, total bedrooms, population, households, ocean proximity, and geographic coordinates

---

## ⚙️ Pipeline Design

### 1. Stratified Sampling
Rather than a random train/test split, this project bins `median_income` into 5 income categories and uses `StratifiedShuffleSplit` to ensure the test set has the same income distribution as the full dataset. This avoids a common pitfall where a random split accidentally over- or under-represents certain income brackets, which would bias model evaluation.

### 2. Preprocessing Pipeline
Built using `ColumnTransformer` to handle numerical and categorical features differently in a single, reusable pipeline:

- **Numerical features** → median imputation for missing values, followed by standard scaling
- **Categorical features** (`ocean_proximity`) → one-hot encoding with unknown categories handled gracefully

```python
num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attributes),
    ("cat", cat_pipeline, cat_attributes)
])
```

### 3. Model Training
A `RandomForestRegressor` is trained on the preprocessed training data. Both the trained model and the fitted preprocessing pipeline are saved using `joblib`, so inference later doesn't require retraining or refitting the pipeline from scratch.

### 4. Inference Mode
On subsequent runs, the script detects the saved model exists, loads it along with the pipeline, transforms new unseen input data through the exact same preprocessing steps, and writes predictions to `output.csv`.

---

## 🚀 How to Run

```bash
python main.py
```

- **First run:** trains the model on `housing.csv`, saves `model.pkl` and `pipeline.pkl`, and creates held-out test files (`input.csv`, `input_without_label.csv`)
- **Subsequent runs:** loads the saved model and pipeline, predicts on `input_without_label.csv`, and writes results with predictions to `output.csv`

---

## 📁 Project Structure

```
California-Housing-Price-Prediction/
│
├── housing.csv               # Original dataset
├── main.py                   # Training + inference script
├── model.pkl                 # Saved trained model (generated after first run)
├── pipeline.pkl               # Saved preprocessing pipeline (generated after first run)
├── input.csv                  # Held-out test set with labels (generated)
├── input_without_label.csv    # Held-out test set without labels, used for inference (generated)
├── output.csv                  # Final predictions (generated)
└── README.md
```

---

## 🧠 What This Project Demonstrates

- Avoiding sampling bias using stratified splitting based on a meaningful feature (income), rather than a naive random split
- Building reusable, leak-free preprocessing with `ColumnTransformer` and `Pipeline`, so the exact same transformations apply to training and inference data
- Structuring a script to separate training and inference cleanly using model persistence, closer to how a real pipeline would be deployed than a single notebook run
- Hands-on experience with the core scikit-learn workflow: impute → scale → encode → train → persist → predict

---

## 📝 Note

This project was built as a guided learning exercise to understand core end-to-end ML pipeline design before applying these concepts to independent analysis projects. It's an early step in a broader learning path: Excel → SQL → Power BI → Python → Statistics → Data Science → ML → AI.

---

## 👤 Author

**Mukul** — Aspiring Data Analyst, building toward AI & SaaS entrepreneurship

[LinkedIn](https://www.linkedin.com/in/mukulyadav1409/)
