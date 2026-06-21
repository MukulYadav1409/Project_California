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

# 1  - Load the Data
data = pd.read_csv("housing.csv")

#2 - Create a stratified test set

data["income_cat"] = pd.cut(data["median_income"], bins = [0, 1.5, 3, 4.5, 6, np.inf], labels= [1,2,3,4,5])

split = StratifiedShuffleSplit(n_splits= 1, test_size= 0.2, random_state= 42)

for train_indices, test_indices in split.split(data, data["income_cat"]):
    strat_train_set = data.loc[train_indices].drop("income_cat", axis= 1)
    strat_test_set = data.loc[test_indices].drop("income_cat", axis = 1)

# We will work on the copy of training data
housing = strat_train_set.copy()

# 3 - Creating features and labels

housing_label = housing['median_house_value'].copy()
housing = housing.drop("median_house_value", axis = 1)

# 4 - Differntiating Categorical and Numerical

cat_attributes = ['ocean_proximity']
num_attributes = housing.drop(["ocean_proximity"], axis = 1).columns.tolist()

# 5 - Making PipeLine

num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy= "median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot", OneHotEncoder(handle_unknown= "ignore"))
])

# 6 - Making Full Pipeline
full_pipeline = ColumnTransformer([
    ("num", num_pipeline, num_attributes),
    ("cat", cat_pipeline, cat_attributes)
])

housing_prepared = full_pipeline.fit_transform(housing)
# print(housing_prepared.shape)
# print(housing_prepared)

# 7 - Training the Models

# Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(housing_prepared, housing_label)
lin_predict = lin_reg.predict(housing_prepared)

# lin_rmse = root_mean_squared_error(housing_label, lin_predict)
# print(f"The root_mean_squared Error for Linear Regression is : {lin_rmse}")

lin_rmses = -cross_val_score(lin_reg, housing_prepared, housing_label, cv = 10, scoring = "neg_root_mean_squared_error")
print(pd.Series(lin_rmses).describe())

# Decision Tree
dec_tree_reg = DecisionTreeRegressor()
dec_tree_reg.fit(housing_prepared, housing_label)
dec_tree_predict = dec_tree_reg.predict(housing_prepared)

# dec_tree_rmse = root_mean_squared_error(housing_label, dec_tree_predict)
# print(f"The root_mean_squared Error for Linear Regression is : {dec_tree_rmse}")

dec_tree_rmses = -cross_val_score(dec_tree_reg, housing_prepared, housing_label, cv = 10, scoring = "neg_root_mean_squared_error")
print(pd.Series(dec_tree_rmses).describe())

# Random Forest
random_forest_reg = RandomForestRegressor()
random_forest_reg.fit(housing_prepared, housing_label)
random_forest_predict = random_forest_reg.predict(housing_prepared)

# random_forest_rmse = root_mean_squared_error(housing_label, random_forest_predict)
# print(f"The root_mean_squared Error for Linear Regression is : {random_forest_rmse}")

random_forest_rmses = -cross_val_score(random_forest_reg, housing_prepared, housing_label, cv = 10, scoring = "neg_root_mean_squared_error")
print(pd.Series(random_forest_rmses).describe())