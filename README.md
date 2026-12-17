# House Price Prediction System Using Machine Learning

A beginner-friendly, end-to-end B.Tech Information Technology academic project built with **Python**, **Pandas**, **NumPy**, **Scikit-learn**, **Matplotlib**, **Seaborn**, **Plotly**, **Joblib**, and **Streamlit**.

---

## Project Overview

This interactive web dashboard analyzes residential property data (`Housing.csv`), trains and compares two regression algorithms (**Linear Regression** and **Random Forest Regressor**) using an identical Scikit-learn preprocessing pipeline, selects the better-performing model based on held-out test metrics, and serves live house price estimates in the dataset's original numeric price units.

---

## Dataset Summary (`Housing.csv`)

- **Rows:** 2,000 records (0 missing values, 0 duplicate rows)
- **Dropped Identifier:** `Id`
- **Numeric Features:** `Area` (sq ft), `Bedrooms`, `Bathrooms`, `Floors`, `YearBuilt`
- **Categorical Features:** `Location` (`Downtown`, `Urban`, `Suburban`, `Rural`), `Condition` (`Excellent`, `Good`, `Fair`, `Poor`), `Garage` (`Yes`, `No`)
- **Target Variable:** `Price` (in original dataset numeric units, ranging from `50,005` to `999,656`)

---

## Model Evaluation Results (80/20 Train-Test Split, `random_state=42`)

| Model | Train R² | Test R² | Test MAE | Test RMSE | Selected |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression** | `0.0099` | `-0.0067` | `243,241.98` | `279,859.73` | **Yes (Best)** |
| **Random Forest Regressor** | `0.3622` | `-0.0548` | `248,911.86` | `286,471.51` | No |

> **Honest Analytical Note:** Because the input features in this dataset exhibit near-zero correlation with `Price` (for example, `Area` vs `Price` correlation is `0.0015`), `Random Forest Regressor` overfits training noise (higher Train R² `0.3622` but worse Test RMSE `286,471.51`). **Linear Regression** generalizes better on unseen test records and is automatically selected and saved to `model.pkl`.

---

## Project Folder Structure

```text
house-price-prediction/
├── .streamlit/
│   └── config.toml          # Blue-and-white Streamlit theme configuration
├── screenshots/             # Live screenshots captured from the running app
│   ├── 01_home.png
│   ├── 02_dataset_analysis.png
│   ├── 03_visualizations.png
│   ├── 04_prediction.png
│   └── 05_model_performance.png
├── app.py                   # Multi-page Streamlit web application
├── train_model.py           # Data cleaning, preprocessing, training, and model selection
├── generate_report.py       # Script that generates Project_Report.pdf from real metrics
├── Housing.csv              # Dataset (2,000 records)
├── model.pkl                # Saved Scikit-learn Pipeline + evaluation metadata
├── Project_Report.pdf       # 17-section academic project report
├── requirements.txt         # Python package dependencies
└── README.md                # Project documentation
```

---

## How to Run Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train and evaluate the models (regenerates `model.pkl`):**
   ```bash
   python train_model.py
   ```

3. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```

4. **Optional – Regenerate the PDF report:**
   ```bash
   python generate_report.py
   ```

---

## Streamlit Dashboard Pages

1. **Home** – Project overview, KPI summary, workflow, and tech stack.
2. **Dataset Analysis** – Interactive table filtering, summary statistics, and schema/quality checks.
3. **Visualizations** – Interactive Plotly and static Matplotlib/Seaborn charts (Price distribution, Area vs Price, Location boxplots, Condition/Garage bars, Correlation heatmap).
4. **House Price Prediction** – Property feature input form using the exact trained Scikit-learn pipeline, displaying estimates in original dataset units.
5. **Model Performance** – Transparent metrics table, MAE/RMSE comparison, Actual vs. Predicted scatter plot, Feature Importance chart, and Residual distribution.
