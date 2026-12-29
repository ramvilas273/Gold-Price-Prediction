# Gold Price Prediction

Estimating the daily price of the gold ETF (`GLD`) from other market indicators using regression models.

## Problem Statement

Given the same day’s values of the S&P 500 (`SPX`), an oil ETF (`USO`), a silver ETF (`SLV`) and the EUR/USD exchange rate, estimate `GLD`.

This is a same-day estimate, not a forecast of future prices.

## Dataset

`gold_price_data.csv` has 2,290 rows and 6 columns (`Date`, `SPX`, `GLD`, `USO`, `SLV`, `EUR/USD`), covering January 2008 to May 2018. It has no missing values or duplicate rows.

## Workflow

1. **EDA:** target distribution, correlations, time-series trends and pair plots.
2. **Feature engineering:** calendar fields, 5-day rolling means, daily differences and a silver-to-oil ratio (16 features).
3. **Modeling:** Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, KNN and Gradient Boosting on an 80/20 random split.
4. **Validation and tuning:** 5-fold cross-validation and a grid search for Random Forest.
5. **Further experiments:** XGBoost and LightGBM with extra momentum, trend and volatility features, with and without a log target.

## Results

### Random split

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Random Forest (tuned) | 1.03 | 1.58 | 0.995 |
| Random Forest | 1.03 | 1.58 | 0.995 |
| Gradient Boosting | 1.48 | 2.11 | 0.992 |
| Decision Tree | 1.51 | 2.20 | 0.991 |
| KNN (k=5) | 3.79 | 5.78 | 0.939 |
| Linear Regression | 5.07 | 6.49 | 0.923 |
| Ridge | 5.05 | 6.49 | 0.923 |
| Lasso | 4.95 | 6.54 | 0.922 |

XGBoost and LightGBM, using the extra features, reached R² of 0.996 to 0.997.

### Unseen time periods

- **5-fold CV (unshuffled):** mean R² was negative for all seven base models, from -1.51 to -0.05.
- **Chronological split:** R² for XGBoost and LightGBM ranged from -1.61 to -0.91.

## Key Takeaways

- `SLV` has the strongest linear relationship with `GLD` (correlation 0.87).
- `SLV`, its 5-day average and `Year` are the most important features in the tree models.
- **The high random-split scores do not carry over to later periods.** Neighboring days appear in both train and test, so these scores should not be read as forecasting accuracy.

## Limitations and Next Steps

- Use a chronological split and `TimeSeriesSplit` for model selection and tuning. KNN’s `k` is currently chosen on the test set.
- Fit the scaler inside each cross-validation fold using a `Pipeline`.
- Try predicting next-day returns using only information available beforehand.

## How to Run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost lightgbm jupyter
jupyter notebook gold_price.ipynb
```

Keep `gold_price_data.csv` in the same folder as the notebook. Running it also creates `gold_price_cleaned.csv`.

## Project Files

| File | Description |
|---|---|
| `gold_price.ipynb` | Analysis, modeling and insights |
| `gold_price_data.csv` | Input data |
| `README.md` | Project overview |

## Author

**Ram Vilas Hasanapuram**  
[GitHub](https://github.com/ramvilas273) · [LinkedIn](https://linkedin.com/in/ram-vilas)
