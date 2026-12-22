# CO₂ Emissions Prediction Using Machine Learning

## Project Overview

This project explores how Machine Learning can be used to predict vehicle CO₂ emissions based on engine characteristics and fuel consumption.

I developed three Linear Regression models using Python and Scikit-learn to understand the relationship between vehicle features and CO₂ emissions, compare model performance, and evaluate prediction accuracy.

This is a hands-on learning project inspired by my Machine Learning coursework, where I implemented the workflow independently to strengthen my understanding of model development and evaluation.

## Problem Statement

Vehicle CO₂ emissions depend on several characteristics, including engine size, fuel consumption, and vehicle type.

The objective of this project is to build Machine Learning models that predict CO₂ emissions based on selected vehicle features and analyze which features provide better predictive performance.

## Project Objectives

- Explore and understand a real-world vehicle dataset.
- Perform Exploratory Data Analysis (EDA).
- Visualize relationships between vehicle features and CO₂ emissions.
- Develop Simple and Multiple Linear Regression models.
- Evaluate model performance using standard regression metrics.
- Compare models to identify the best-performing approach.

## Dataset

The project uses the Fuel Consumption and CO₂ Emissions dataset containing vehicle specifications and fuel consumption information.

**Dataset Source:** [Fuel Consumption CO₂ Dataset](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv)

- **Total Records:** 1,067 vehicles
- **Total Features:** 13 columns
- **Target Variable:** `CO2EMISSIONS`

### Selected Features

| Feature | Description |
|---|---|
| `ENGINESIZE` | Vehicle engine size in liters |
| `FUELCONSUMPTION_COMB_MPG` | Combined fuel consumption in miles per gallon |
| `CO2EMISSIONS` | Vehicle CO₂ emissions in grams per kilometer |

## Machine Learning Models

Three regression models were developed and evaluated.

**Model 1: Simple Linear Regression**
- Input: Engine Size
- Output: CO₂ Emissions

**Model 2: Simple Linear Regression**
- Input: Fuel Consumption (MPG)
- Output: CO₂ Emissions

**Model 3: Multiple Linear Regression**
- Inputs: Engine Size and Fuel Consumption (MPG)
- Output: CO₂ Emissions

## Project Workflow

1. Import required Python libraries.
2. Load the dataset using Pandas.
3. Perform Exploratory Data Analysis.
4. Check missing values and duplicate records.
5. Analyze feature relationships using visualizations.
6. Select input features and target variable.
7. Split the dataset into training and testing sets.
8. Train Simple Linear Regression models.
9. Train a Multiple Linear Regression model.
10. Generate predictions using test data.
11. Evaluate model performance.
12. Compare the results of all three models.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook / Google Colab

## Model Evaluation

The models were evaluated using the following regression metrics:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| MSE | Measures average squared prediction error |
| RMSE | Measures prediction error in the target's original unit |
| R² Score | Measures how much variation in the target is explained by the model |

## Results

The Multiple Linear Regression model achieved the best performance among the three models.

| Model | MAE | MSE | RMSE | R² Score |
|---|---:|---:|---:|---:|
| Engine Size | 24.10 | 985.94 | 31.40 | 0.762 |
| Fuel Consumption (MPG) | 17.73 | 776.21 | 27.86 | 0.812 |
| Multiple Linear Regression | 14.29 | 466.11 | 21.59 | 0.887 |

### Best Model

**Multiple Linear Regression using Engine Size and Fuel Consumption**

- MAE: 14.29 g/km
- RMSE: 21.59 g/km
- R² Score: 0.8873

The model explains approximately 88.73% of the variation in CO₂ emissions on the test dataset.

Combining both features improved predictive performance compared with using either feature individually.

## Key Learnings

Through this project, I gained practical experience in:

- Understanding and preparing a dataset for Machine Learning.
- Performing Exploratory Data Analysis.
- Visualizing relationships between variables.
- Selecting features and target variables.
- Splitting data into training and testing sets.
- Training regression models using Scikit-learn.
- Making predictions on unseen test data.
- Evaluating models using regression metrics.
- Comparing different models and interpreting their performance.

## Limitations & Future Improvements

- The current models use only two selected features.
- Additional vehicle characteristics may improve prediction performance.
- The project uses a single train-test split for evaluation.
- Future work could explore cross-validation, feature engineering, and other regression algorithms.
- The model should be tested on additional datasets before being used for real-world prediction.

## Repository Contents

`CO2_Emissions_Prediction.ipynb`

Contains the complete project workflow, including data exploration, visualizations, model training, predictions, evaluation, and comparison.

## Author

**Muhammad Shayan Haider**

BS Computer Science Undergraduate | Aspiring Data Scientist

- [GitHub](https://github.com/ShayanHaider0)
- [LinkedIn](https://www.linkedin.com/in/muhammad-shayan-haider-3781ab2b1/)

---

*This project was developed as part of my ongoing Machine Learning learning journey, with a focus on understanding and implementing concepts through hands-on practice.*