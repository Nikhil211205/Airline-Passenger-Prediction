import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error
import numpy as np

# Load the dataset
file_path = "C:\\Programming\\Airline Passenegr Prediction\\airline_extended_final.csv"
df = pd.read_csv(file_path)

# Convert 'Flight_Date' to datetime format
df['Flight_Date'] = pd.to_datetime(df['Flight_Date'])

# Set Flight_Date as the index
df.set_index('Flight_Date', inplace=True)

# Resample data to monthly level and count passengers per airline
airline_monthly = df.groupby(['Airline']).resample('ME').size().unstack(level=0, fill_value=0)

# Forecast for each airline using ARIMA
forecast_results = {}
rmse_results = {}
months = pd.date_range(start="2025-01-01", periods=12, freq='ME')

for airline in airline_monthly.columns:
    airline_data = airline_monthly[airline].asfreq('ME')

    # Split into train and test sets (e.g., last 12 months for testing)
    train = airline_data[:-12]
    test = airline_data[-12:]

    # Check stationarity using Augmented Dickey-Fuller test
    adf_result = adfuller(train.dropna())

    differenced = False
    if adf_result[1] > 0.05:
        train = train.diff().dropna()
        differenced = True

    # Fit ARIMA model
    model = ARIMA(train, order=(1, 1, 1), enforce_stationarity=False, enforce_invertibility=False)
    model_fit = model.fit()

    # Forecast for 12 months
    forecast = model_fit.forecast(steps=12)

    # Restore trend if differencing was applied
    if differenced:
        last_value = airline_data.iloc[-13]  # one step before test starts
        forecast = forecast.cumsum() + last_value

    # Save forecast and calculate RMSE
    forecast_results[airline] = forecast.values
    rmse = np.sqrt(mean_squared_error(test, forecast))
    rmse_results[airline] = rmse

# Convert forecast results to DataFrame
forecast_df = pd.DataFrame(forecast_results, index=months)
print("Forecasted Passenger Counts (2025):")
print(forecast_df)

# Print RMSE for each airline
print("\nRMSE for each Airline:")
for airline, error in rmse_results.items():
    print(f"{airline}: {error:.2f}")

# Plot the forecasted passengers using a line chart
plt.figure(figsize=(12, 6))
for airline in forecast_df.columns:
    plt.plot(forecast_df.index, forecast_df[airline], marker='o', linestyle='-', label=f"{airline} (RMSE: {rmse_results[airline]:.2f})")

plt.xlabel('Month')
plt.ylabel('Predicted Passengers')
plt.title('Predicted Passenger Count per Airline (2025) - ARIMA with RMSE')
plt.legend()
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.show()
