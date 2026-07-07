# Dungeons & Dragons Monster Challenge Rating Predictor

## Technologies
- Python
- Pandas
- scikit-learn
- Streamlit
- MySQL
- Matplotlib
- Joblib

![Streamlit App](images/streamlit_app_gif.gif)

## Project Overview

This project is the machine learning stage of a larger Dungeons and Dragons analytics pipeline. Following SQL-based data cleaning, feature engineering, and exploration, a Linear Regression model was trained to predict monster Challenge Rating from its attributes. This trained model was then used to create an interactive Streamlit web application.

## Dataset

This project was made using the **DnD 5e Monsters** dataset from Kaggle.

**Source:**
https://www.kaggle.com/datasets/mrpantherson/dnd-5e-monsters

Before being used in this project, this dataset was cleaned, feature engineered, and explored in a separate SQL project.

That project includes:

- Importing the raw Kaggle dataset into MySQL
- Data Cleaning
- Feature Engineering
- Exploratory Data Analysis

Repository:
https://github.com/bruceanton/Dungeons-and-Dragons-Monsters-EDA

This dataset includes 762 distinct monsters. The features used in this specific project are Armor Class (AC), Hitpoints (HP), Creature Type, Size, Legendary Status, and all six Ability Scores (Strength, Dexterity, Constitution, Wisdom, Intelligence, Charisma).

## Model

This project utilizes Linear Regression from the sklearn library. Two distinct data processing pipelines were created for numeric features and categorical features - allowing the Linear Regression model to train itself on them. 

Numeric Features Preprocessing Pipeline:
- Imputed missing values with the median value
- Standardized data so no one feature unfairly dominated another

Categorical Features Preprocessing Pipeline:
- Imputed missing values with the most common value
- One-Hot-Encoded features

The dataset was split into:
- 80% training
- 20% testing
using sklearn's 'train_test_split()'.

## Results

The model achieved a Mean Absolute Error (MAE) of approximately 1.29, meaning that predictions differ from the true Challenge Rating by roughly 1.29 Challenge Rating levels on average.

The model's Coefficient of Determination (R²) was approximately 0.9094.

![Predicted vs. Actual Plot](images/predicted_vs_actual.png)

As seen in the **Predicted vs. Actual Plot** above, the model captures the overall relationship between the selected features and Challenge Rating quite well. While predictions generally follow the ideal 45° reference line, prediction error increases for high Challenge Rating monsters. This suggests that extremely powerful monsters may have characteristics which are not fully captured by the selected features. This could also be due to the small amount of high - Challenge Rating monsters included in the training set.

![Residual Plot](images/residual.png)

Residuals remain approximately centered around zero. However, variance increases as Challenge Rating increases. 

## Streamlit App

![Streamlit App](images/streamlit_app.png)

Users can customize a Dungeons and Dragons creature using the available fields. When they are satisfied, they can press the 'Predict Challenge Rating' button at the bottom of the page to see the Challenge Rating for their creature predicted by this model.

## Future Improvements

Future improvements include:
- Looking closer at feature importance
- Training and comparing another predictive model, such as a Random Forest predictor