# Time Series Forecasting Dashboard

A Streamlit-based web application for time series forecasting using Facebook Prophet. Upload your CSV data, configure parameters, train models, and visualize forecasts with confidence intervals.

## Features

- 📊 **Interactive Dashboard**: Built with Streamlit for easy data exploration and model configuration
- 📈 **Prophet Integration**: Leverage Facebook Prophet for robust time series forecasting
- 🎯 **Performance Metrics**: Track model accuracy with MAE and MAPE
- 📉 **Interactive Visualizations**: Plotly-powered charts with confidence intervals
- 💾 **Model Persistence**: Save and load trained models for reuse
- 🔮 **Future Forecasting**: Generate predictions for custom time periods
- ⚙️ **Flexible Configuration**: Adjust train/test split, seasonality mode, and date ranges

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd "Time Series Forecasting Dashboard"
   ```

2. **Install dependencies**:
   ```bash
   pip install streamlit pandas prophet plotly joblib numpy
   ```

## Usage

1. **Start the application**:
   ```bash
   streamlit run app.py
   ```

2. **Upload your data**:
   - Upload a CSV file containing time series data
   - Select the date column and target variable
   - Filter the date range as needed

3. **Configure training**:
   - Adjust the train/test split ratio (50%-95%)
   - Choose seasonality mode (additive or multiplicative)

4. **Train and evaluate**:
   - Click "Train model" to fit Prophet on your data
   - View performance metrics (MAE, MAPE)
   - Explore the forecast visualization with confidence intervals

5. **Model persistence**:
   - Save trained models to `artifacts/prophet_model.pkl`
   - Load saved models for prediction
   - Generate forecasts for custom periods (1-365 days)

6. **Export results**:
   - Download forecast data as CSV

## Project Structure

```
.
├── app.py                  # Main Streamlit application
├── src/
│   ├── trainer.py         # Prophet model training and utilities
│   └── metrics.py         # Evaluation metrics (MAE, MAPE)
└── artifacts/             # Saved models (auto-created)
```

## Technologies

- **[Streamlit](https://streamlit.io/)**: Web application framework
- **[Prophet](https://facebook.github.io/prophet/)**: Time series forecasting
- **[Plotly](https://plotly.com/)**: Interactive visualizations
- **[Pandas](https://pandas.pydata.org/)**: Data manipulation
- **[Joblib](https://joblib.readthedocs.io/)**: Model serialization

## Model Details

### Prophet Configuration

- **Seasonality Mode**: Configurable (additive or multiplicative)
- **Confidence Interval**: 90% (interval_width=0.9)
- **Automatic Components**:
  - Trend detection
  - Seasonality (yearly, weekly, daily when applicable)
  - Holiday effects (if configured)

### Evaluation Metrics

- **MAE (Mean Absolute Error)**: Average absolute difference between predicted and actual values
- **MAPE (Mean Absolute Percentage Error)**: Percentage-based error metric (ignores near-zero actuals)

## Data Requirements

Your CSV file should contain:
- A **date column** (any parseable date format)
- A **target column** (numeric values to forecast)
- At least **10 valid rows** after data cleaning

## Example Workflow

```python
# Data is automatically processed to:
# 1. Parse dates with pd.to_datetime()
# 2. Rename columns to Prophet format (ds, y)
# 3. Remove invalid/missing values
# 4. Sort by date
# 5. Split into train/test sets
# 6. Fit Prophet model
# 7. Generate forecasts with confidence intervals
```

## Model Persistence

Models are saved using joblib:
- Default path: `artifacts/prophet_model.pkl`
- Includes all fitted parameters and seasonality components
- Load models to generate future forecasts without retraining

## Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## License

This project is provided as-is for educational and commercial use.

---

**Note**: Ensure your Python environment has sufficient memory for large datasets. Prophet may take several seconds to minutes depending on data size and frequency.
