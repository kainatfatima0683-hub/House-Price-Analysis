import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load Dataset
df = pd.read_csv("data/enhanced_house_price_dataset.csv")

print("=" * 60)
print("HOUSE PRICE ANALYSIS")
print("=" * 60)

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

# ============================================================
# STEP 2: DATA QUALITY & CLEANING ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("DATA QUALITY & CLEANING ANALYSIS")
print("=" * 60)

# Check unique values in categorical columns
categorical_columns = df.select_dtypes(include=["object", "string"]).columns

print("\nCategorical Feature Values:")
for column in categorical_columns:
    print(f"\n{column}:")
    print(df[column].value_counts())

# Check numerical columns
numerical_columns = df.select_dtypes(include=["int64", "float64"]).columns

print("\n" + "-" * 60)
print("Numerical Feature Ranges")
print("-" * 60)

for column in numerical_columns:
    print(
        f"{column}: "
        f"Min={df[column].min()}, "
        f"Max={df[column].max()}, "
        f"Mean={df[column].mean():.2f}"
    )

# Check invalid values
print("\n" + "-" * 60)
print("Invalid / Zero Value Check")
print("-" * 60)

for column in numerical_columns:
    zero_count = (df[column] == 0).sum()
    print(f"{column}: {zero_count} zero values")

# Final data quality summary
print("\n" + "-" * 60)
print("FINAL DATA QUALITY CHECK")
print("-" * 60)

print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Rows:", df.duplicated().sum())
print("Total Rows:", len(df))
print("Total Columns:", len(df.columns))

print("\nData quality inspection completed successfully.")

# ============================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================



print("\n" + "=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Create output directory
import os
os.makedirs("outputs/figures", exist_ok=True)

# ------------------------------------------------------------
# 1. Price Distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.hist(df["Price"], bins=30, edgecolor="black")
plt.title("Distribution of House Prices")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")
plt.tight_layout()
plt.savefig("outputs/figures/price_distribution.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# 2. Area vs Price
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.scatter(df["Area"], df["Price"], alpha=0.6)
plt.title("Area vs House Price")
plt.xlabel("Area")
plt.ylabel("House Price")
plt.tight_layout()
plt.savefig("outputs/figures/area_vs_price.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# 3. Age vs Price
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.scatter(df["Age"], df["Price"], alpha=0.6)
plt.title("House Age vs House Price")
plt.xlabel("Age of House")
plt.ylabel("House Price")
plt.tight_layout()
plt.savefig("outputs/figures/age_vs_price.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# 4. Locality Rating vs Price
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.scatter(df["Locality Rating"], df["Price"], alpha=0.6)
plt.title("Locality Rating vs House Price")
plt.xlabel("Locality Rating")
plt.ylabel("House Price")
plt.tight_layout()
plt.savefig("outputs/figures/locality_rating_vs_price.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# 5. Average Price by City
# ------------------------------------------------------------

city_price = df.groupby("City")["Price"].mean().sort_values()

plt.figure(figsize=(10, 6))
city_price.plot(kind="bar")
plt.title("Average House Price by City")
plt.xlabel("City")
plt.ylabel("Average House Price")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/figures/average_price_by_city.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# 6. Average Price by Number of Bedrooms
# ------------------------------------------------------------

bedroom_price = df.groupby("Bedrooms")["Price"].mean()

plt.figure(figsize=(10, 6))
bedroom_price.plot(kind="bar")
plt.title("Average House Price by Number of Bedrooms")
plt.xlabel("Number of Bedrooms")
plt.ylabel("Average House Price")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/average_price_by_bedrooms.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# 7. Average Price by Furnishing
# ------------------------------------------------------------

furnishing_price = df.groupby("Furnishing")["Price"].mean().sort_values()

plt.figure(figsize=(10, 6))
furnishing_price.plot(kind="bar")
plt.title("Average House Price by Furnishing Type")
plt.xlabel("Furnishing Type")
plt.ylabel("Average House Price")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("outputs/figures/average_price_by_furnishing.png", dpi=300)
plt.show()

# ------------------------------------------------------------
# 8. Correlation Analysis
# ------------------------------------------------------------

numeric_df = df.select_dtypes(include=["int64", "float64"])

correlation = numeric_df.corr()["Price"].sort_values(ascending=False)

print("\nCorrelation with House Price:")
print(correlation)

print("\nEDA completed successfully.")

# ============================================================
# STEP 4: FEATURE ENGINEERING & PREPROCESSING
# ============================================================



print("\n" + "=" * 60)
print("FEATURE ENGINEERING & PREPROCESSING")
print("=" * 60)

# Separate features and target
X = df.drop("Price", axis=1)
y = df["Price"]

# Identify numerical and categorical features
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "string"]
).columns.tolist()

print("\nNumerical Features:")
print(numerical_features)

print("\nCategorical Features:")
print(categorical_features)

# Numerical preprocessing
numerical_transformer = Pipeline(
    steps=[
        ("scaler", StandardScaler())
    ]
)

# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Combined preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Set Shape:")
print(X_train.shape)

print("\nTesting Set Shape:")
print(X_test.shape)

# Fit preprocessing on training data only
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print("\nProcessed Training Shape:")
print(X_train_processed.shape)

print("\nProcessed Testing Shape:")
print(X_test_processed.shape)

print("\nPreprocessing completed successfully.")

# ============================================================
# STEP 5: MACHINE LEARNING MODEL TRAINING & COMPARISON
# ============================================================

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

print("\n" + "=" * 60)
print("MACHINE LEARNING MODEL TRAINING & COMPARISON")
print("=" * 60)

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42,
        max_depth=10
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=12,
        n_jobs=-1
    )
}

results = []

# Train and evaluate each model
for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    # Train model
    model.fit(X_train_processed, y_train)

    # Predictions
    y_pred = model.predict(X_test_processed)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"MAE      : {mae:,.2f}")
    print(f"RMSE     : {rmse:,.2f}")
    print(f"R2 Score : {r2:.4f}")

# Create comparison table
results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:,.2f}".format,
            "RMSE": "{:,.2f}".format,
            "R2 Score": "{:.4f}".format
        }
    )
)

# Select best model based on R2 Score
best_model_name = results_df.loc[
    results_df["R2 Score"].idxmax(),
    "Model"
]

print("\nBest Model:")
print(best_model_name)

print("\nModel comparison completed successfully.")# ============================================================
# STEP 5: MACHINE LEARNING MODEL TRAINING & COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("MACHINE LEARNING MODEL TRAINING & COMPARISON")
print("=" * 60)

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42,
        max_depth=10
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=12,
        n_jobs=-1
    )
}

results = []

# Train and evaluate each model
for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    # Train model
    model.fit(X_train_processed, y_train)

    # Predictions
    y_pred = model.predict(X_test_processed)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    print(f"MAE      : {mae:,.2f}")
    print(f"RMSE     : {rmse:,.2f}")
    print(f"R2 Score : {r2:.4f}")

# Create comparison table
results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(
    results_df.to_string(
        index=False,
        formatters={
            "MAE": "{:,.2f}".format,
            "RMSE": "{:,.2f}".format,
            "R2 Score": "{:.4f}".format
        }
    )
)

# Select best model based on R2 Score
best_model_name = results_df.loc[
    results_df["R2 Score"].idxmax(),
    "Model"
]

print("\nBest Model:")
print(best_model_name)

print("\nModel comparison completed successfully.")

# ============================================================
# STEP 6: BEST MODEL ANALYSIS
# ============================================================

import matplotlib.pyplot as plt
import numpy as np

print("\n" + "=" * 60)
print("BEST MODEL ANALYSIS")
print("=" * 60)

# Get best model
best_model = models[best_model_name]

# Generate predictions
best_predictions = best_model.predict(X_test_processed)

# ------------------------------------------------------------
# 1. Actual vs Predicted Prices
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.6
)

# Perfect prediction reference line
min_price = min(y_test.min(), best_predictions.min())
max_price = max(y_test.max(), best_predictions.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.tight_layout()

plt.savefig(
    "outputs/figures/actual_vs_predicted.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 2. Residual Analysis
# ------------------------------------------------------------

residuals = y_test - best_predictions

plt.figure(figsize=(10, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.6
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Residual Analysis")
plt.xlabel("Predicted House Price")
plt.ylabel("Prediction Error (Residual)")
plt.tight_layout()

plt.savefig(
    "outputs/figures/residual_analysis.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 3. Residual Distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    residuals,
    bins=30,
    edgecolor="black"
)

plt.title("Distribution of Prediction Errors")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "outputs/figures/residual_distribution.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 4. Linear Regression Coefficients
# ------------------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

coefficients = best_model.coef_

coefficient_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Absolute_Impact": np.abs(coefficients)
})

coefficient_df = coefficient_df.sort_values(
    by="Absolute_Impact",
    ascending=False
)

print("\nTop 15 Features by Model Impact:")
print(
    coefficient_df.head(15).to_string(
        index=False
    )
)

# ------------------------------------------------------------
# 5. Feature Impact Visualization
# ------------------------------------------------------------

top_features = coefficient_df.head(15).sort_values(
    by="Absolute_Impact"
)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.title("Top Features Influencing House Price")
plt.xlabel("Linear Regression Coefficient")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "outputs/figures/feature_impact.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 6. Final Prediction Performance
# ------------------------------------------------------------

final_mae = mean_absolute_error(
    y_test,
    best_predictions
)

final_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        best_predictions
    )
)

final_r2 = r2_score(
    y_test,
    best_predictions
)

print("\n" + "-" * 60)
print("FINAL MODEL PERFORMANCE")
print("-" * 60)

print(f"Selected Model : {best_model_name}")
print(f"MAE            : {final_mae:,.2f}")
print(f"RMSE           : {final_rmse:,.2f}")
print(f"R2 Score       : {final_r2:.4f}")

print("\nBest model analysis completed successfully.")

# ============================================================
# STEP 6: BEST MODEL ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("BEST MODEL ANALYSIS")
print("=" * 60)

# Get best model
best_model = models[best_model_name]

# Generate predictions
best_predictions = best_model.predict(X_test_processed)

# ------------------------------------------------------------
# 1. Actual vs Predicted Prices
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.scatter(
    y_test,
    best_predictions,
    alpha=0.6
)

# Perfect prediction reference line
min_price = min(y_test.min(), best_predictions.min())
max_price = max(y_test.max(), best_predictions.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.tight_layout()

plt.savefig(
    "outputs/figures/actual_vs_predicted.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 2. Residual Analysis
# ------------------------------------------------------------

residuals = y_test - best_predictions

plt.figure(figsize=(10, 6))

plt.scatter(
    best_predictions,
    residuals,
    alpha=0.6
)

plt.axhline(
    y=0,
    linestyle="--"
)

plt.title("Residual Analysis")
plt.xlabel("Predicted House Price")
plt.ylabel("Prediction Error (Residual)")
plt.tight_layout()

plt.savefig(
    "outputs/figures/residual_analysis.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 3. Residual Distribution
# ------------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    residuals,
    bins=30,
    edgecolor="black"
)

plt.title("Distribution of Prediction Errors")
plt.xlabel("Prediction Error")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(
    "outputs/figures/residual_distribution.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 4. Linear Regression Coefficients
# ------------------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

coefficients = best_model.coef_

coefficient_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients,
    "Absolute_Impact": np.abs(coefficients)
})

coefficient_df = coefficient_df.sort_values(
    by="Absolute_Impact",
    ascending=False
)

print("\nTop 15 Features by Model Impact:")
print(
    coefficient_df.head(15).to_string(
        index=False
    )
)

# ------------------------------------------------------------
# 5. Feature Impact Visualization
# ------------------------------------------------------------

top_features = coefficient_df.head(15).sort_values(
    by="Absolute_Impact"
)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.title("Top Features Influencing House Price")
plt.xlabel("Linear Regression Coefficient")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    "outputs/figures/feature_impact.png",
    dpi=300
)

plt.show()

# ------------------------------------------------------------
# 6. Final Prediction Performance
# ------------------------------------------------------------

final_mae = mean_absolute_error(
    y_test,
    best_predictions
)

final_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        best_predictions
    )
)

final_r2 = r2_score(
    y_test,
    best_predictions
)

print("\n" + "-" * 60)
print("FINAL MODEL PERFORMANCE")
print("-" * 60)

print(f"Selected Model : {best_model_name}")
print(f"MAE            : {final_mae:,.2f}")
print(f"RMSE           : {final_rmse:,.2f}")
print(f"R2 Score       : {final_r2:.4f}")

print("\nBest model analysis completed successfully.")

