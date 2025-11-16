import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.statespace.sarimax import SARIMAX
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    Prophet = None
    PROPHET_AVAILABLE = False
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

class TimeSeriesForecaster:
    def __init__(self):
        self.scaler = MinMaxScaler()

    def generate_time_series(self, periods=365):
        """Generate synthetic time series data with trend and seasonality"""
        np.random.seed(42)

        dates = pd.date_range(start='2022-01-01', periods=periods, freq='D')

        # Trend component
        trend = np.linspace(100, 200, periods)

        # Seasonal component (yearly)
        seasonal = 20 * np.sin(2 * np.pi * np.arange(periods) / 365)

        # Weekly seasonality
        weekly = 10 * np.sin(2 * np.pi * np.arange(periods) / 7)

        # Noise
        noise = np.random.normal(0, 5, periods)

        # Combine components
        values = trend + seasonal + weekly + noise

        df = pd.DataFrame({
            'date': dates,
            'value': values
        })

        return df

    def sarima_forecast(self, train, test, order=(1,1,1), seasonal_order=(1,1,1,7)):
        """SARIMA forecasting"""
        print("\n📈 Training SARIMA model...")

        model = SARIMAX(
            train['value'],
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=False,
            enforce_invertibility=False
        )

        fitted_model = model.fit(disp=False)

        # Forecast
        forecast = fitted_model.forecast(steps=len(test))

        # Calculate metrics
        mae = mean_absolute_error(test['value'], forecast)
        rmse = np.sqrt(mean_squared_error(test['value'], forecast))

        print(f"✓ SARIMA MAE: {mae:.2f}")
        print(f"✓ SARIMA RMSE: {rmse:.2f}")

        return forecast.values, mae, rmse

    def prophet_forecast(self, train, test):
        """Prophet forecasting"""
        if not PROPHET_AVAILABLE:
            print("\n⚠️  Prophet is not installed — using Moving Average as fallback for Prophet forecasts.")
            preds, mae, rmse = self.moving_average_forecast(train, test, window=7)
            return preds, mae, rmse

        print("\n📈 Training Prophet model...")

        # Prepare data for Prophet
        train_prophet = train.rename(columns={'date': 'ds', 'value': 'y'})

        model = Prophet(
            daily_seasonality=True,
            weekly_seasonality=True,
            yearly_seasonality=True,
            seasonality_mode='additive'
        )

        model.fit(train_prophet)

        # Create future dataframe
        future = pd.DataFrame({'ds': test['date']})
        forecast = model.predict(future)

        # Calculate metrics
        mae = mean_absolute_error(test['value'], forecast['yhat'])
        rmse = np.sqrt(mean_squared_error(test['value'], forecast['yhat']))

        print(f"✓ Prophet MAE: {mae:.2f}")
        print(f"✓ Prophet RMSE: {rmse:.2f}")

        return forecast['yhat'].values, mae, rmse

    def moving_average_forecast(self, train, test, window=7):
        """Simple moving average forecast"""
        print(f"\n📈 Calculating {window}-day Moving Average...")

        # Use last 'window' values to predict
        predictions = []
        history = list(train['value'].tail(window))

        for i in range(len(test)):
            pred = np.mean(history)
            predictions.append(pred)
            # Update history with actual value (in real scenario, use predicted)
            if i < len(test) - 1:
                history.pop(0)
                history.append(test['value'].iloc[i])

        predictions = np.array(predictions)

        mae = mean_absolute_error(test['value'], predictions)
        rmse = np.sqrt(mean_squared_error(test['value'], predictions))

        print(f"✓ Moving Average MAE: {mae:.2f}")
        print(f"✓ Moving Average RMSE: {rmse:.2f}")

        return predictions, mae, rmse

    def plot_forecasts(self, train, test, sarima_pred, prophet_pred, ma_pred):
        """Visualize all forecasts"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))

        # SARIMA
        axes[0, 0].plot(train['date'], train['value'], label='Training Data', color='blue', alpha=0.6)
        axes[0, 0].plot(test['date'], test['value'], label='Actual', color='green', linewidth=2)
        axes[0, 0].plot(test['date'], sarima_pred, label='SARIMA Forecast', color='red', linestyle='--', linewidth=2)
        axes[0, 0].set_title('SARIMA Forecast', fontsize=12, fontweight='bold')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        # Prophet
        axes[0, 1].plot(train['date'], train['value'], label='Training Data', color='blue', alpha=0.6)
        axes[0, 1].plot(test['date'], test['value'], label='Actual', color='green', linewidth=2)
        axes[0, 1].plot(test['date'], prophet_pred, label='Prophet Forecast', color='orange', linestyle='--', linewidth=2)
        axes[0, 1].set_title('Prophet Forecast', fontsize=12, fontweight='bold')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        # Moving Average
        axes[1, 0].plot(train['date'], train['value'], label='Training Data', color='blue', alpha=0.6)
        axes[1, 0].plot(test['date'], test['value'], label='Actual', color='green', linewidth=2)
        axes[1, 0].plot(test['date'], ma_pred, label='Moving Average', color='purple', linestyle='--', linewidth=2)
        axes[1, 0].set_title('Moving Average Forecast', fontsize=12, fontweight='bold')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        # Model Comparison
        models = ['SARIMA', 'Prophet', 'Moving Avg']
        mae_scores = [
            mean_absolute_error(test['value'], sarima_pred),
            mean_absolute_error(test['value'], prophet_pred),
            mean_absolute_error(test['value'], ma_pred)
        ]

        axes[1, 1].bar(models, mae_scores, color=['red', 'orange', 'purple'], alpha=0.7)
        axes[1, 1].set_title('Model Comparison (MAE)', fontsize=12, fontweight='bold')
        axes[1, 1].set_ylabel('Mean Absolute Error')
        axes[1, 1].grid(axis='y', alpha=0.3)

        plt.tight_layout()
        plt.savefig('forecast_results.png', dpi=300, bbox_inches='tight')
        print("\n✓ Forecast visualization saved")
        plt.show()

    def run_pipeline(self):
        """Execute forecasting pipeline"""
        print("\n" + "="*60)
        print("Time Series Forecasting Pipeline")
        print("="*60)

        # Generate data
        print("\n📊 Generating time series data...")
        df = self.generate_time_series(periods=365)
        print(f"✓ Generated {len(df)} days of data")

        # Split data
        train_size = int(len(df) * 0.8)
        train = df[:train_size].copy()
        test = df[train_size:].copy()

        print(f"✓ Training set: {len(train)} days")
        print(f"✓ Test set: {len(test)} days")

        # Run forecasts
        sarima_pred, sarima_mae, sarima_rmse = self.sarima_forecast(train, test)
        prophet_pred, prophet_mae, prophet_rmse = self.prophet_forecast(train, test)
        ma_pred, ma_mae, ma_rmse = self.moving_average_forecast(train, test)

        # Summary
        print("\n" + "="*60)
        print("Model Performance Summary")
        print("="*60)

        results_df = pd.DataFrame({
            'Model': ['SARIMA', 'Prophet', 'Moving Average'],
            'MAE': [sarima_mae, prophet_mae, ma_mae],
            'RMSE': [sarima_rmse, prophet_rmse, ma_rmse]
        })

        print(results_df.to_string(index=False))
        results_df.to_csv('model_comparison.csv', index=False)
        print("\n✓ Results saved to 'model_comparison.csv'")

        # Save forecasts
        forecasts_df = pd.DataFrame({
            'date': test['date'],
            'actual': test['value'],
            'sarima': sarima_pred,
            'prophet': prophet_pred,
            'moving_average': ma_pred
        })
        forecasts_df.to_csv('forecasts.csv', index=False)
        print("✓ Forecasts saved to 'forecasts.csv'")

        # Visualize
        print("\n📈 Generating visualizations...")
        self.plot_forecasts(train, test, sarima_pred, prophet_pred, ma_pred)

        print("\n" + "="*60)
        print("Pipeline Complete!")
        print("="*60 + "\n")

if __name__ == "__main__":
    forecaster = TimeSeriesForecaster()
    forecaster.run_pipeline()
