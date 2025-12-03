import pandas as pd

f = pd.read_csv('outputs/weekly/weekly_forecasts.csv')
p = f[f['product_id'] == 'FOODS_1_018_CA_2_validation'].sort_values('forecast_week')
print('Forecast values:')
print(p[['forecast_week', 'point_forecast', 'lower_80', 'upper_80']].to_string())
print(f'\nForecast range: {p["point_forecast"].min():.2f} to {p["point_forecast"].max():.2f}')
print(f'Number of forecast weeks: {len(p)}')

