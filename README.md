# Poultry Sales ML Models

Machine learning models predicting egg production and sales performance for a small poultry farm (Mabu Poultry), built on a synthetic 6-month dataset while learning ML fundamentals.

## What it does
- Regression: predicts eggs_collected from feed_quality_score and temperature_c
- Classification: predicts sales_level (High/Low) from the same features
- Compares Logistic Regression vs Random Forest
- Checks for data leakage before modelling (broilers_sold excluded, since it almost perfectly determines the target)

## Key findings
- Broilers_sold correlates 0.999 with total_revenue, eggs_collected only 0.114 - broilers drive revenue, not eggs
- Linear Regression (R2=0.59) genuinely learned a pattern in eggs_collected
- Classification models (Logistic Regression 0.44, Random Forest 0.42) performed at or below chance level without broilers_sold, confirming feed quality and temperature alone don't predict sales_level

## Note
This dataset is synthetic, built with realistic but artificial relationships and random noise. Results are illustrative of ML concepts, not a real business model.

## Concepts used
- train/test split
- Linear Regression, Logistic Regression, Random Forest
- MAE, R2, accuracy, confusion matrix, classification report
- One-hot encoding, data leakage, class balance checks

## Files
- poultry_sales_ml_models.ipyn` - main analysis
- mabu_poultry_6months.csv - raw data
