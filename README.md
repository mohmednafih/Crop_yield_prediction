<div align="center">
  <img src="static/agriculture.svg" width="480" alt="Illustrated agricultural landscape">
  <h1>Crop Yield Prediction</h1>
  <p>Estimate crop yield in tons per hectare from soil, weather, and farming inputs.</p>
  <p><strong>Python</strong> · <strong>Streamlit</strong> · <strong>scikit-learn</strong> · <strong>pandas</strong></p>
  <p><a href="#quick-start">Quick start</a> · <a href="#prediction-inputs">Prediction inputs</a> · <a href="#notebook-workflow">Notebook workflow</a> · <a href="#model-and-evaluation">Model and evaluation</a></p>
</div>

## Quick start

Use Python 3.11 or 3.12. The saved model and scaler were exported with scikit-learn 1.6.1.

```bash
git clone https://github.com/mohmednafih/Crop_yield_prediction.git
cd Crop_yield_prediction
python -m venv .venv
```

Activate the environment in PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, use `source .venv/bin/activate`.

Install the dependencies and start Streamlit from the repository root so the app can find the CSV and model files.

```bash
python -m pip install streamlit pandas joblib scikit-learn==1.6.1
python -m streamlit run app.py
```

Open `http://localhost:8501`, enter the field conditions, and select **Predict Crop Yield**. The app uses the bundled model, so you can run a prediction without retraining it.

## Prediction inputs

| Input | Supported values |
| --- | --- |
| Region | North, South, East, West |
| Soil type | Sandy, Clay, Loam, Peaty, Chalky, Silt |
| Crop | Rice, Wheat, Maize, Cotton, Soybean, Barley |
| Weather condition | Sunny, Rainy, Cloudy |
| Rainfall | Millimeters (mm) |
| Temperature | Degrees Celsius (°C) |
| Fertilizer and irrigation | Yes or no for each |
| Days to harvest | Whole days |

## Notebook workflow

The [training notebook](Crop_Yield_Prediction%28Project%29%20%283%29.ipynb) takes the dataset from inspection through model export.

1. **Load and inspect the data.** Read `crop_yield.csv` with pandas. Inspect the shape, column names, first and last rows, and data types. The notebook records 1,000,000 rows and 10 columns, with zero missing values and zero duplicate rows.
2. **Explore category distributions.** Use `value_counts()` and bar charts for region, crop, fertilizer use, irrigation use, and weather condition. Use a pie chart for soil type.
3. **Convert boolean fields to integers.** Cast `Fertilizer_Used` and `Irrigation_Used` to integer values, with `False` mapped to `0` and `True` mapped to `1`.
4. **One-hot encode categorical fields.** Apply `pd.get_dummies(..., drop_first=True, dtype=int)` to `Region`, `Soil_Type`, `Crop`, and `Weather_Condition`. This creates 15 indicator columns and leaves one reference category per field.
5. **Combine and clean the feature table.** Append the indicator columns to the original DataFrame with `pd.concat(..., axis=1)`. Check the resulting shape, sample rows, missing values, and data types, then drop the four original categorical columns.
6. **Inspect numeric distributions and correlations.** Plot boxplots for rainfall, temperature, and days to harvest. Plot a heatmap of the numeric correlation matrix. The notebook retains the rows after these checks.
7. **Separate features and target.** Use `Yield_tons_per_hectare` as the regression target and the other 20 columns as predictors.
8. **Split and scale the data.** Use an 80/20 train–test split with `random_state=42`. Fit `MinMaxScaler` on the training features, then use that fitted scaler to transform both splits.
9. **Train and evaluate three regressors.** Fit linear regression, a decision tree, and a random forest with 120 trees. Generate predictions for the held-out test set and compare R² and MAPE. The notebook also calculates MAE, MSE, and RMSE for linear regression.
10. **Export the model and scaler.** Save the fitted linear regression model and scaler with `joblib.dump()` as `crop_yield_model.pkl` and `crop_yield_scaler.pkl`. The Streamlit app loads both files for inference.

To rerun the notebook in Colab, place the CSV at `/content/crop_yield.csv`. In local Jupyter, install `numpy`, `matplotlib`, and `seaborn` alongside the app dependencies and point `pd.read_csv()` at your local copy of the CSV.

## Model and evaluation

The table uses the saved notebook outputs for the held-out test set.

| Model | Test R² | Test MAPE |
| --- | ---: | ---: |
| Linear regression | **0.9130** | **12.65%** |
| Decision tree | 0.8156 | 17.36% |
| Random forest (120 trees) | 0.9076 | 12.97% |

Linear regression led the comparison. Its test MAE was **0.3996 tons per hectare**, its RMSE was **0.5008 tons per hectare**, and its MSE was **0.2508 (tons per hectare)²**.

For each prediction, the app encodes the form inputs, aligns the columns with the training schema, and applies the saved scaler before passing the input to the fitted model.

The dashboard calculates **R²** and **mean absolute percentage error (MAPE)** over all 1,000,000 rows in [the bundled dataset](crop_yield.csv), including training rows. The dashboard displays MAPE as a decimal, so `0.11` represents 11%.

## Repository guide

| File | Purpose |
| --- | --- |
| [app.py](app.py) | Streamlit interface, input preprocessing, and inference |
| [crop_yield.csv](crop_yield.csv) | Dataset with the target column `Yield_tons_per_hectare` |
| [crop_yield_model.pkl](crop_yield_model.pkl) | Fitted linear regression model |
| [crop_yield_scaler.pkl](crop_yield_scaler.pkl) | Fitted feature scaler |
| [Training notebook](Crop_Yield_Prediction%28Project%29%20%283%29.ipynb) | Data exploration, preprocessing, and model comparison |
