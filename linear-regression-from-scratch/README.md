# Linear Regression from Scratch

A Python implementation of Linear Regression built from scratch without using scikit-learn or other ML libraries. This project demonstrates the fundamental mathematics behind linear regression using only NumPy and Pandas for data manipulation.

## Project Overview

This project implements a simple linear regression model to predict weight based on height using a dataset of 25,000 samples. The implementation includes:

- Custom Linear Regression class with mathematical formulas
- Data exploration and visualization
- Model evaluation metrics (RMSE, R², MAE, MSE)
- Residual analysis

## Project Structure

```
linear-regression-from-scratch/
│
├── linear_regression_scratch.py          # Main implementation of Linear Regression class
├── exploration_and_visualization.ipynb   # Data analysis and model training notebook
├── README.md                             # Project documentation
├── data/
│   └── height_weight.csv                 # Dataset (25,000 samples)
└── images/                               # Generated plots and visualizations
```

## Features

The `LinearRegressionScratch` class includes:

- **fit(x, y)**: Trains the model using the least squares method
- **predict(x)**: Makes predictions on new data
- **Evaluation Metrics**:
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - Mean Absolute Error (MAE)
  - R² Score (Coefficient of Determination)
- **summary()**: Displays all metrics at once

## Model Performance

The model was trained on the height-weight dataset with the following results:

| Metric       | Score  |
| ------------ | ------ |
| **RMSE**     | 10.08  |
| **R² Score** | 0.253  |
| **MAE**      | 8.04   |
| **MSE**      | 101.59 |

**Interpretation**:

- The R² score of 0.253 indicates that the model explains approximately 25% of the variance in weight based on height alone.
- An RMSE of ~10 pounds suggests the model's predictions are off by about 10 pounds on average.
- While not highly accurate, this demonstrates the fundamentals of linear regression for a simple single-feature prediction problem.

## Installation & Requirements

### Prerequisites

```bash
pip install pandas numpy matplotlib seaborn
```

### Required Libraries

- `pandas` - Data manipulation and analysis
- `numpy` - Numerical computations
- `matplotlib` - Data visualization
- `seaborn` - Statistical data visualization

## Usage

### 1. Using the Linear Regression Class

```python
from linear_regression_scratch import LinearRegressionScratch
import pandas as pd

# Load data
df = pd.read_csv('./data/height_weight.csv')
X = df['Height(Inches)'].to_numpy()
y = df['Weight(Pounds)']

# Initialize and train model
model = LinearRegressionScratch()
model.fit(X, y)

# Make predictions
predictions = model.predict(X)

# Evaluate model
model.summary(y, predictions)

# View model parameters
print(f"Beta0 (Intercept): {model.beta0}")
print(f"Beta1 (Slope): {model.beta1}")
```

### 2. Running the Jupyter Notebook

Open and run `exploration_and_visualization.ipynb` to see:

- Data exploration and statistical analysis
- Correlation analysis between height and weight
- Model training and evaluation
- Visualization of regression line
- Residual analysis
- Actual vs Predicted plots

### 3. Making Predictions

```python
# Predict weight for a person who is 70 inches tall
height = 70
predicted_weight = model.predict(height)
print(f"Predicted weight: {predicted_weight} pounds")
```

## Mathematical Foundation

### Linear Regression Formula

The model uses the equation:
$$y = \beta_0 + \beta_1 x$$

Where:

- $\beta_1 = \frac{\sum(x - \bar{x})(y - \bar{y})}{\sum(x - \bar{x})^2}$ (Slope)
- $\beta_0 = \bar{y} - \beta_1\bar{x}$ (Intercept)

### Evaluation Metrics

- **MSE**: $\frac{1}{n}\sum(y_{true} - y_{pred})^2$
- **RMSE**: $\sqrt{\frac{1}{n}\sum(y_{true} - y_{pred})^2}$
- **MAE**: $\frac{1}{n}\sum|y_{true} - y_{pred}|$
- **R²**: $1 - \frac{\sum(y_{true} - y_{pred})^2}{\sum(y_{true} - \bar{y})^2}$

## Dataset

**Source**: Height-Weight Dataset

- **Samples**: 25,000
- **Features**:
  - Height (in inches)
  - Weight (in pounds)
- **File**: `data/height_weight.csv`

## Learning Objectives

This project is ideal for understanding:

1. How linear regression works under the hood
2. Implementation of mathematical formulas in Python
3. Model evaluation and interpretation
4. Data visualization techniques
5. Object-oriented programming for ML models
