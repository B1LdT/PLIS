import scipy
import numpy as np
import pandas as pd
import os
N = 50000
sampler = scipy.stats.qmc.LatinHypercube(d=4, seed=42)
sample_01 = sampler.random(n=N)
l_bounds = [0.7, 0.05, 0.0, 0.1]
u_bounds = [1.3, 2.00, 0.1, 0.6]
scaled_sample = scipy.stats.qmc.scale(sample_01, l_bounds, u_bounds)
s_over_k, T, r, sigma = scaled_sample.T

K = 1.0     
S = K * s_over_k
d1 = (np.log(s_over_k) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
d2 = (np.log(s_over_k) + (r - sigma**2 / 2) * T) / (sigma * np.sqrt(T))
put_price =  K * np.exp(-r * T) * scipy.stats.norm.cdf(-d2) - S * scipy.stats.norm.cdf(-d1)
delta = -scipy.stats.norm.cdf(-d1)
gamma = scipy.stats.norm.pdf(d1) / (S * sigma * np.sqrt(T))
vega = S * np.sqrt(T) * scipy.stats.norm.pdf(d1)

df = pd.DataFrame({
    "s_over_k" : s_over_k,
    "T": T,
    "r": r,
    "sigma": sigma,
    "put_price": put_price,
    "delta": delta,
    "gamma": gamma,
    "vega": vega,
})
os.makedirs("reference", exist_ok=True)
df.to_csv("reference/bs_put_dataset.csv", index=False, float_format="%.6f")
