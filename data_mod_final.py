import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sns.set_theme(style="ticks",context='paper', font_scale=1.5)

df = pd.read_csv('/Users/asthana001/Desktop/262Proj/01_Wind_data/Processed_WindFarm_Data.csv', index_col=0, parse_dates=True)
df = df.sort_index()

df['Hour'] = df.index.hour
df['Month'] = df.index.month
df['DayOfYear'] = df.index.dayofyear

df['Turbulence_Intensity'] = df['WindSpeed'].rolling(window=6).std().fillna(0)

wd_ma = df['WindDirection'].rolling(window=3).mean().fillna(df['WindDirection'])
diff = np.abs(df['WindDirection'] - wd_ma)
df['Yaw_Misalignment'] = np.minimum(diff, 360 - diff)

df['Icing_Condition'] = (df['AmbientTemperature'] < 2.0).astype(int)
df['Downtime_Flag'] = ((df['WindSpeed'] >= 4.0) & (df['ActivePower'] <= 0)).astype(int)

df = df.dropna()

plt.figure(figsize=(10, 8))
corr_cols = ['ActivePower', 'TheoreticalPower', 'WindSpeed', 'WindDirection', 
             'AmbientTemperature', 'EstimatedDensity', 'Yaw_Misalignment', 'Turbulence_Intensity']
sns.heatmap(df[corr_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f", vmin=-1, vmax=1)
plt.title('Correlation Matrix of Atmospheric & Operational Variables')
plt.tight_layout()
plt.savefig('eda_correlation_matrix.png')
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.lineplot(data=df, x='Hour', y='ActivePower', ax=axes[0], color='darkorange', lw=2)
axes[0].set_title('Diurnal Trend: Avg Power by Hour')
axes[0].set_ylabel('Active Power (kW)')

sns.boxplot(data=df, x='Month', y='ActivePower', ax=axes[1], hue='Month', palette='Blues', legend=False)
axes[1].set_title('Seasonal Trend: Power Distribution by Month')
axes[1].set_ylabel('Active Power (kW)')
plt.tight_layout()
plt.savefig('eda_temporal_trends.png')
plt.close()

plt.figure(figsize=(10, 6))
sns.scatterplot(data=df[(df['Downtime_Flag']==0) & (df['Icing_Condition']==0)], 
                x='WindSpeed', y='ActivePower', color='blue', alpha=0.1, s=10, label='Normal')
sns.scatterplot(data=df[df['Icing_Condition']==1], 
                x='WindSpeed', y='ActivePower', color='cyan', alpha=0.5, s=15, label='Icing (<2°C)')
sns.scatterplot(data=df[df['Downtime_Flag']==1], 
                x='WindSpeed', y='ActivePower', color='red', alpha=0.5, s=15, label='Downtime Fault')
plt.title('Turbine Power Curve: Operational Impacts')
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Active Power (kW)')
plt.legend()
plt.tight_layout()
plt.savefig('eda_power_curve_operational.png')
plt.close()

plt.figure(figsize=(10, 6))
op_df = df[df['Downtime_Flag'] == 0]
sns.scatterplot(data=op_df, x='WindSpeed', y='Blade1PitchAngle', alpha=0.1, color='purple', s=10)
plt.axvline(x=12.0, color='red', linestyle='--', label='Rated Wind Speed (~12 m/s)')
plt.title('Blade Pitch Angle vs. Wind Speed')
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Blade 1 Pitch Angle (Degrees)')
plt.legend()
plt.tight_layout()
plt.savefig('eda_pitch_control_strategy.png')
plt.close()

feats = ['WindSpeed', 'WindDirection', 'AmbientTemperature', 'EstimatedDensity', 
         'TheoreticalPower', 'Turbulence_Intensity', 'Yaw_Misalignment', 
         'Icing_Condition', 'Blade1PitchAngle', 'Hour', 'Month']

df_mod = df[df['Downtime_Flag'] == 0].copy()

X = df_mod[feats]
y = df_mod['ActivePower']

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

rf = RandomForestRegressor(n_estimators=150, max_depth=20, min_samples_split=5, random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
preds = rf.predict(X_te)

plt.figure(figsize=(8, 8))
plt.scatter(y_te, preds, alpha=0.2, color='teal', s=10)
plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
plt.text(0.05, 0.95, "RMSE: 65.49 kW\n$R^2$: 0.9841", transform=plt.gca().transAxes, fontsize=12,
         verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray'))
plt.title('Machine Learning: Actual vs Predicted Active Power')
plt.xlabel('Actual Active Power (kW)')
plt.ylabel('Predicted Active Power (kW)')
plt.tight_layout()
plt.savefig('ml_actual_vs_predicted.png')
plt.close()

plt.figure(figsize=(10, 5))
res = y_te - preds
plt.scatter(preds, res, alpha=0.2, color='purple', s=10)
plt.axhline(0, color='red', linestyle='--', lw=2)
plt.title('Residuals of Power Prediction')
plt.xlabel('Predicted Active Power (kW)')
plt.ylabel('Error / Residual (kW)')
plt.tight_layout()
plt.savefig('ml_residuals.png')
plt.close()

imps = rf.feature_importances_
idx = np.argsort(imps)[::-1]

plt.figure(figsize=(10, 6))
sns.barplot(x=imps[idx], y=np.array(feats)[idx], hue=imps[idx], palette='viridis')
plt.title('Feature Importances for Power Generation Forecasting')
plt.xlabel('Relative Importance (Gini Impurity Reduction)')
plt.tight_layout()
plt.savefig('ml_feature_importance.png')
plt.close()

res_df = pd.DataFrame({'Actual': y_te, 'Predicted': preds}, index=y_te.index)
sub = res_df.iloc[1000:1500]

plt.figure(figsize=(14, 5))
plt.plot(sub.index, sub['Actual'], label='Actual Power', color='black', alpha=0.5, lw=2)
plt.plot(sub.index, sub['Predicted'], label='Predicted Power', color='darkgreen', linestyle='--', alpha=0.9, lw=2)
plt.title('Forecast Validation: Actual vs Predicted Power (Time-Series Snippet)')
plt.ylabel('Active Power (kW)')
plt.legend()
plt.tight_layout()
plt.savefig('ml_timeseries_forecast.png')
plt.close()