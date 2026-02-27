import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import norm, weibull_min

sns.set_theme(style="ticks", context='paper', font_scale=1.5)

R = 63.0                 
A = np.pi * (R**2)  
p_max = 1780.0  
v_in = 4.0           
v_rat = 12.0           
v_out = 25.0         
eta = 0.95 * 0.80 

def get_pwr(v, wd, t):
    if v < v_in or v > v_out:
        return 0.0
    
    rho = 100129.0 / (287.058 * (t + 273.15))
    lam = 0.63 + (11.23 / 3) 
    
    cp = 0.73 * ((151.0 / lam) - 13.2) * np.exp(-18.4 / lam)
    cp = np.clip(cp, 0, 0.40) 
    
    p = (0.5 * rho * A * (v**3) * cp * eta) / 1000.0
    
    if 80 <= wd <= 100:
        p *= 0.85 
        
    return min(p, p_max)

dates = pd.date_range(start="2026-01-01", end="2026-01-31", freq="10min")
df = pd.DataFrame(index=dates)
df['Hour'] = df.index.hour
df['DayOfYear'] = df.index.dayofyear

df['WindSpeed'] = 7.0 + np.sin(df['Hour']/24 * 2 * np.pi) * 3 + np.random.normal(0, 1.5, len(df))
df['WindDirection'] = (180 + np.sin(df['DayOfYear']/365 * 2 * np.pi) * 90) % 360
df['Temperature'] = 15.0 + np.sin((df['Hour'] - 6)/24 * 2 * np.pi) * 5 + np.random.normal(0, 1.0, len(df))

X = df[['Hour', 'DayOfYear']]
m_ws = RandomForestRegressor(n_estimators=50, random_state=42).fit(X, df['WindSpeed'])
m_wd = RandomForestRegressor(n_estimators=50, random_state=42).fit(X, df['WindDirection'])
m_t = RandomForestRegressor(n_estimators=50, random_state=42).fit(X, df['Temperature'])

f_dates = pd.date_range(start="2026-02-01", periods=144, freq="10min")
f_X = pd.DataFrame({'Hour': f_dates.hour, 'DayOfYear': f_dates.dayofyear})

f_df = pd.DataFrame(index=f_dates)
f_df['ws'] = m_ws.predict(f_X)
f_df['wd'] = m_wd.predict(f_X)
f_df['t'] = m_t.predict(f_X)

f_df['ws_sd'] = 1.2  
f_df['wd_sd'] = 15.0 
f_df['t_sd'] = 2.0 

ts_res = []
all_p = []
all_w = []

v_phys = np.vectorize(get_pwr)

for ts, row in f_df.iterrows():
    s_ws = np.clip(norm.rvs(loc=row['ws'], scale=row['ws_sd'], size=2000), 0, 35)
    s_wd = norm.rvs(loc=row['wd'], scale=row['wd_sd'], size=2000) % 360
    s_t = norm.rvs(loc=row['t'], scale=row['t_sd'], size=2000)
    
    sim_p = v_phys(s_ws, s_wd, s_t)
    
    all_p.extend(sim_p)
    all_w.extend(s_ws)
    
    ts_res.append({
        'Timestamp': ts,
        'Mean_Power': np.mean(sim_p),
        'P10_Power': np.percentile(sim_p, 10), 
        'P50_Power': np.percentile(sim_p, 50), 
        'P90_Power': np.percentile(sim_p, 90)  
    })
    
ts_df = pd.DataFrame(ts_res).set_index('Timestamp')
all_w = np.array(all_w)
all_p = np.array(all_p)

plt.figure(figsize=(10, 6))
sns.histplot(all_w, bins=50, kde=False, color='skyblue', stat='density')

shape, loc, scale = weibull_min.fit(all_w, floc=0)
x = np.linspace(0, 25, 100)
plt.plot(x, weibull_min.pdf(x, shape, loc, scale), 'r-', lw=2, label=f'Weibull Fit (k={shape:.2f}, c={scale:.2f})')

plt.title('Monte Carlo Inputs: Overall Wind Speed Distribution')
plt.xlabel('Hub Height Wind Speed (m/s)')
plt.ylabel('Probability Density')
plt.axvline(v_in, color='gray', linestyle='--', label='Cut-in')
plt.axvline(v_rat, color='black', linestyle='--', label='Rated')
plt.legend()
plt.tight_layout()
plt.savefig('mc_weibull_wind_distribution.png')
plt.close()

plt.figure(figsize=(10, 6))
p_only = all_p[all_p > 10] 
sns.histplot(p_only, bins=50, kde=True, color='teal', stat='percent')
plt.title('Overall Probabilistic Distribution of Electricity Generation')
plt.xlabel('Forecasted Active Power (kW)')
plt.ylabel('Percentage Occurrence (%)')
plt.tight_layout()
plt.savefig('mc_probabilistic_power_forecast.png')
plt.close()

plt.figure(figsize=(10, 6))
idx = np.random.choice(len(all_w), 5000, replace=False)
sns.scatterplot(x=all_w[idx], y=all_p[idx], alpha=0.1, color='darkblue', s=15, label='Integrated Forecast Outcomes')

vr = np.linspace(0, 30, 100)
pt = [get_pwr(v, 180.0, 15.0) for v in vr]
plt.plot(vr, pt, color='red', lw=2.5, label='Physics Predicted Power')

plt.title('Sensitivity Analysis: Integrated Power Output vs Wind Speed')
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Active Power (kW)')
plt.legend()
plt.tight_layout()
plt.savefig('mc_sensitivity_power_curve.png')
plt.close()

plt.figure(figsize=(14, 6))
plt.plot(ts_df.index, ts_df['P50_Power'], color='darkblue', lw=2, linestyle='--', label='P50 Forecast (Median)')
plt.plot(ts_df.index, ts_df['Mean_Power'], color='black', lw=2.5, label='Expected Mean Generation')

plt.title('Integrated Probabilistic Electricity Generation Forecast (24-Hour Horizon)')
plt.xlabel('Time (10-Minute Standardized Intervals)')
plt.ylabel('Active Power (kW)')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('integrated_probabilistic_power_forecast.png')
plt.close()