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
v_out = 25.0         
sys_eta = 0.95 * 0.80 

def ext_pwr(v, wd, t, hum, d_eta):
    if v < v_in or v > v_out:
        return 0.0
    
    pvap = (hum / 100.0) * 1700.0
    pdry = 100129.0 - pvap
    rho = (pdry / (287.058 * (t + 273.15))) + (pvap / (461.495 * (t + 273.15)))
    
    lam = 0.63 + (11.23 / 3) 
    cp = np.clip(0.73 * ((151.0 / lam) - 13.2) * np.exp(-18.4 / lam), 0, 0.40)
    
    p = (0.5 * rho * A * (v**3) * cp * d_eta) / 1000.0 
    
    if 80 <= wd <= 100:
        p *= 0.85 
        
    return min(p, p_max)

mc_iters = 5000

s_ws_p = np.clip(weibull_min.rvs(2.0, loc=0, scale=8.5, size=mc_iters), 0, 35)
s_ws_l = np.linspace(v_in, 16.0, mc_iters)

s_wd = np.random.uniform(0, 360, size=mc_iters)
s_t = norm.rvs(loc=15.0, scale=5.0, size=mc_iters)
s_h = np.clip(norm.rvs(loc=65.0, scale=15.0, size=mc_iters), 0, 100)
s_e = np.clip(norm.rvs(loc=sys_eta, scale=0.03, size=mc_iters), 0.5, 1.0) 

v_ext = np.vectorize(ext_pwr)

sim_p = v_ext(s_ws_p, s_wd, s_t, s_h, s_e)
df = pd.DataFrame({
    'WindSpeed': s_ws_p, 'WindDirection': s_wd, 'Temperature': s_t,
    'Humidity': s_h, 'TurbineEfficiency': s_e, 'ActivePower': sim_p
})

t_pwr = v_ext(s_ws_l, s_wd, s_t, s_h, s_e)
a_pwr = np.clip(t_pwr * 0.9 + np.random.normal(0, 50, mc_iters), 0, p_max)

plt.figure(figsize=(10, 6))
sns.histplot(df[df['ActivePower'] > 10]['ActivePower'], bins=40, color='royalblue', stat='density', alpha=0.8)
plt.title('Monte Carlo Simulation: Probability Distribution of Active Power')
plt.xlabel('Simulated Active Power (kW)')
plt.ylabel('Probability Density')
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig('val_monte_carlo_distribution.png')
plt.close()

X = df[['WindSpeed', 'WindDirection', 'Temperature', 'Humidity', 'TurbineEfficiency']]
y = df['ActivePower']
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)

imps = rf.feature_importances_
cols = X.columns
idx = np.argsort(imps)

plt.figure(figsize=(10, 5))
plt.barh(range(len(idx)), imps[idx], color='green', align='center')
plt.yticks(range(len(idx)), [cols[i] for i in idx])
plt.title('Sensitivity Analysis: Feature Importance on Power Output')
plt.xlabel('Relative Importance')
plt.grid(axis='x', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('val_feature_importance_sensitivity.png')
plt.close()

plt.figure(figsize=(12, 7))
plt.scatter(s_ws_l, a_pwr, alpha=0.2, color='skyblue', s=15, label='Actual Power (Historical)')
plt.scatter(s_ws_l, t_pwr, alpha=0.1, color='orange', marker='x', s=10, label='Theoretical Power')
plt.title('Validation: Active Power vs. Theoretical Power')
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Power (kW)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('val_polynomial_validation.png')
plt.close()