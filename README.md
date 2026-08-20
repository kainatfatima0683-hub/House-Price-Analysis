# House Price Analysis

## Project Overview
This project analyzes the factors affecting house prices and uses Machine Learning to predict house prices based on property features.

## Dataset
- Total Records: 2000
- Total Features: 16
- Target Variable: Price

## Features
- Area
- Bedrooms
- Bathrooms
- Stories
- Parking
- Age
- City
- Furnishing
- Main Road
- Guest Room
- Basement
- Water Supply
- Air Conditioning
- Preferred Tenant
- Locality Rating

## Data Analysis
The project includes:
- Dataset inspection
- Missing value analysis
- Duplicate detection
- Statistical summary
- Categorical feature analysis
- Numerical feature analysis
- Correlation analysis
- Feature engineering
- Data preprocessing

## Machine Learning Models
Three regression models were trained and compared:

1. Linear Regression
2. Decision Tree
3. Random Forest

## Model Results

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 111,763.71 | 141,890.92 | 0.7779 |
| Decision Tree | 196,874.79 | 242,270.18 | 0.3525 |
| Random Forest | 137,072.05 | 170,036.22 | 0.6810 |

## Best Model
**Linear Regression**

- MAE: 111,763.71
- RMSE: 141,890.92
- R² Score: 77.79%

## Key Findings
- Bedrooms had the strongest relationship with house price.
- Area was another important factor.
- Bathrooms, locality rating, stories, and parking also influenced price.
- House age showed a weak negative relationship with price.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Tools Used
- PyCharm
- Git
- GitHub

## Skills Learned
- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Data Preprocessing
- Regression Modeling
- Model Evaluation
- Model Comparison
- Data Visualization

## Project Structure

```text
House_Price_Analysis/
│
├── main.py
├── house_price.csv
├── README.md
└── .gitignore