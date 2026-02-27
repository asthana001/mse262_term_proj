import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def calc_pwr(row):
    v = row['WindSpeed']
    rho = row['EstimatedDensity']
    A = np.pi * (63**2) 
    cp = 0.40           
    eg = 0.80       
    eb = 0.95        
    
    if v < 4.0 or v >= 25.0:
        return 0.0
    
    p = 0.5 * rho * A * (v**3) * cp * eg * eb
    return min(p / 1000.0, 1780.0)

df = pd.read_csv('Final_WindFarm_Data.csv', index_col=0, parse_dates=True)
df.index.name = 'Timestamp'
df.sort_index(inplace=True)

cols = ['ActivePower', 'WindSpeed', 'WindDirection', 'AmbientTemperature']
df.dropna(subset=['ActivePower', 'WindSpeed'], how='all', inplace=True)
df[cols] = df[cols].ffill(limit=3)
df.dropna(subset=cols, inplace=True)

df = df[df['WindSpeed'] >= 0]
df = df[df['ActivePower'] >= -50]

df['Year'] = df.index.year
df['Month'] = df.index.month

df['EstimatedDensity'] = 100129.0 / (287.058 * (df['AmbientTemperature'] + 273.15))
df['TheoreticalPower'] = df.apply(calc_pwr, axis=1)

sns.set_theme(style="ticks",context='paper', font_scale=1.5)

plt.figure(figsize=(10, 6))
plt.scatter(df['WindSpeed'], df['ActivePower'], alpha=0.1, s=2, color='blue', label='Actual Power')

v_arr = np.linspace(0, 30, 300)
temp_df = pd.DataFrame({'WindSpeed': v_arr, 'EstimatedDensity': [1.209]*300})
p_arr = temp_df.apply(calc_pwr, axis=1)

plt.plot(v_arr, p_arr, color='red', linestyle='--', linewidth=2.0, label='Theoretical Power')
plt.title('Turbine Power Curve: Actual vs Theoretical')
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Active Power (kW)')
plt.legend()
plt.tight_layout()
plt.savefig('power_curve_validation_eq39.png')
plt.close()

plt.figure(figsize=(10, 6))
sns.kdeplot(df['EstimatedDensity'], linewidth=1.5, fill=True, color='purple')
plt.axvline(1.225, color='black', linestyle='--', label='Sea Level Standard (1.225 kg/m³)')
plt.axvline(1.209, color='orange', linestyle='--', label='100m Standard (15°C) (1.209 kg/m³)')
plt.axvline(1.162, color='purple', linestyle='--', label='Peak calculated density (1.162 kg/m³)')
plt.title('Distribution of Calculated Air Density (100m Hub Height)')
plt.xlabel('Air Density (kg/m³)')
plt.ylabel('Density Frequency')
plt.legend()
plt.tight_layout()
plt.savefig('air_density_distribution_100m.png')
plt.close()

mp = df.groupby('Month')['ActivePower'].mean()
plt.figure(figsize=(10, 6))
sns.barplot(x=mp.index, y=mp.values, color='skyblue')
plt.title('Seasonal Variations: Average Active Power by Month')
plt.xlabel('Month')
plt.ylabel('Average Active Power (kW)')
plt.xticks(range(12), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
plt.tight_layout()
plt.savefig('seasonal_variation.png')
plt.close()

plt.figure(figsize=(10, 6))
plt.scatter(df['WindDirection'], df['ActivePower'], alpha=0.1, s=2, color='green')
plt.title('Impact of Wind Direction on Active Power')
plt.xlabel('Wind Direction (Degrees)')
plt.ylabel('Active Power (kW)')
plt.xlim(0, 360)
plt.tight_layout()
plt.savefig('wind_direction_impact.png')
plt.close()

dp = df['ActivePower'].resample('D').mean()
plt.figure(figsize=(12, 5))
plt.plot(dp.index, dp.values, color='purple', linewidth=1)
plt.title('Long-Term Trends: Daily Average Active Power')
plt.xlabel('Date')
plt.ylabel('Active Power (kW)')
plt.tight_layout()
plt.savefig('long_term_trend.png')
plt.close()

df.to_csv('Processed_WindFarm_Data.csv')