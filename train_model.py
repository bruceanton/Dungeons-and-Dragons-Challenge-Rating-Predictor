import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("data\\SQL_cleaned_dnd_monsters.csv")

df = df.dropna(subset = ["cr_value"])

# Now that everything I need has been loaded, I can start building the model.


# Identifying relevant features and target variable for prediction.

features = [
    "hp", "ac", "type_cleaned", "size", "is_legendary",
    "str", "dex", "con", "int", "wis", "cha"
]

numeric_features = [
    "hp", "ac", "is_legendary",
    "str", "dex", "con", "int", "wis", "cha"
]

categorical_features = [
    "type_cleaned", "size"
]

target = "cr_value"

X = df[features]
y = df[target]

# Preparing the data for the model - replacing NaN numeric values with the median, and standardizing values so no features unfairly overshadow others.

numeric_transformer = Pipeline(
    steps = [
        ("imputer", SimpleImputer(strategy = "median")), 
        ("scaler", StandardScaler())
    ]
)

# Replacing NaN categorical values with the most common, and one_hot_encoding categories so they can be used by the regression model.

categorical_transformer = Pipeline(
    steps = [
        ("imputer", SimpleImputer(strategy = "most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown = "ignore"))
    ]
)

# Applies the correct preprocessing pipeline to each type of feature.

preprocess = ColumnTransformer(
    transformers = [
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Giving steps to the model for when it fits to data.

model = Pipeline(
    steps = [
        ("preprocess", preprocess),
        ("regressor", LinearRegression())
    ]
)

# Standard test/train split.

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size = 0.2,
    random_state = 42
)

# Fitting and evaluating the model's Mean Absolute Error and R² score.

model.fit(X_train, y_train)

preds = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, preds))
print("R²:", r2_score(y_test, preds))


# Evaluating the model's performance via 'Predicted vs. Actual Plot' and storing this plot.

plt.figure(figsize=(8,8))

plt.scatter(y_test, preds)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    linestyle="--"
)

plt.xlabel("Actual CR")
plt.ylabel("Predicted CR")
plt.title("Predicted vs Actual Challenge Rating")

plt.savefig(
    "images\\predicted_vs_actual.png",
    dpi = 300,
    bbox_inches = "tight"
)
plt.close()

# Creating and storing a 'Residual Plot'.

residuals = preds - y_test

plt.figure(figsize = (8,5))

plt.scatter(preds, residuals)

plt.axhline(0, linestyle = "--")

plt.xlabel("Predicted CR")
plt.ylabel("Residual")

plt.title("Residual Plot")

plt.savefig(
    "images\\residual.png",
    dpi = 330,
    bbox_inches = "tight"
)
plt.close()

# Saving the full trained pipeline so that it can be loaded by Streamlit.

joblib.dump(model, "models\\cr_predictor_model.pk1")

