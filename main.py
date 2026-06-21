import os
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def make_pipeline(num_attributes, cat_attributes):
    num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy= "median")),
    ("scaler", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown= "ignore"))
    ])

    # Making Full Pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attributes),
        ("cat", cat_pipeline, cat_attributes)
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    data = pd.read_csv("housing.csv")

    #Create a stratified test set

    data["income_cat"] = pd.cut(data["median_income"], bins = [0, 1.5, 3, 4.5, 6, np.inf], labels= [1,2,3,4,5])

    split = StratifiedShuffleSplit(n_splits= 1, test_size= 0.2, random_state= 42)

    for train_indices, test_indices in split.split(data, data["income_cat"]):
        data.loc[test_indices].drop("income_cat", axis = 1).to_csv("input.csv")
        data.loc[test_indices].drop(["income_cat", "median_house_value"], axis = 1).to_csv("input_without_label.csv")
        housing = data.loc[train_indices].drop("income_cat", axis= 1)

    housing_label = housing['median_house_value'].copy()
    housing_features = housing.drop("median_house_value", axis = 1)

    cat_attributes = ['ocean_proximity']
    num_attributes = housing_features.drop(["ocean_proximity"], axis = 1).columns.tolist()

    pipeline = make_pipeline(num_attributes, cat_attributes)
    housing_prepared = pipeline.fit_transform(housing_features)
    # print(housing_prepared)

    model = RandomForestRegressor(random_state= 42)
    model.fit(housing_prepared, housing_label)

    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("MODEL is Trained, Hurraah!")


else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input_without_label.csv")
    transformed_input = pipeline.transform(input_data)
    predictions = model.predict(transformed_input)
    input_data['median_house_value'] = predictions

    input_data.to_csv("output.csv", index = False)
    print("Inference is DONE, output is in output.csv")