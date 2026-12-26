import os
import scipy.stats
import numpy as np
import pandas as pd
import QuantLib as ql
import time

N = 1000
sampler = scipy.stats.qmc.LatinHypercube(d=4, seed=42)
sample_01 = sampler.random(n=N)
l_bounds = [0.7, 0.05, 0.0, 0.1]
u_bounds = [1.3, 2.00, 0.1, 0.6]
scaled_sample = scipy.stats.qmc.scale(sample_01, l_bounds, u_bounds)
s_over_k, T, r, sigma = scaled_sample.T

K = 1.0
S = K * s_over_k


def price_counter_ql(S, T, r, sigma, step, is_american=True, calc_greeks=True):
    start = time.perf_counter()
    calendar = ql.NullCalendar()
    day_count = ql.Actual365Fixed()
    today = ql.Date(1, 1, 2026)
    ql.Settings.instance().evaluationDate = today

    P_arr, delta_arr, gamma_arr, vega_arr = [], [], [], []
    dsigma = 1e-3

    for s_val, t_val, r_val, sig_val in zip(S, T, r, sigma):
        days = max(1, int(round(float(t_val) * 365)))
        maturity = today + ql.Period(days, ql.Days)

        payoff = ql.PlainVanillaPayoff(ql.Option.Put, float(K))
        if is_american:
            exercise = ql.AmericanExercise(today, maturity)
        else:
            exercise = ql.EuropeanExercise(maturity)

        option = ql.VanillaOption(payoff, exercise)

        spot_handle = ql.QuoteHandle(ql.SimpleQuote(float(s_val)))
        rate_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, float(r_val), day_count))
        div_ts = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.0, day_count))

        sigma_quote = ql.SimpleQuote(float(sig_val))
        vol_ts = ql.BlackVolTermStructureHandle(
            ql.BlackConstantVol(today, calendar, ql.QuoteHandle(sigma_quote), day_count)
        )

        process = ql.BlackScholesMertonProcess(spot_handle, div_ts, rate_ts, vol_ts)
        engine = ql.BinomialVanillaEngine(process, "crr", int(step))
        option.setPricingEngine(engine)

        p = option.NPV()
        P_arr.append(p)

        if calc_greeks:
            delta_arr.append(option.delta())
            gamma_arr.append(option.gamma())

            sigma_quote.setValue(float(sig_val) + dsigma)
            p_up = option.NPV()
            sigma_quote.setValue(float(sig_val) - dsigma)
            p_down = option.NPV()

            vega_arr.append((p_up - p_down) / (2.0 * dsigma))

    if not calc_greeks:
        return np.array(P_arr)
    end = time.perf_counter()
    elapsed_time = end - start
    #print(f"Generation of dataset took {elapsed_time:.6f} seconds")
    return (
        np.array(P_arr),
        np.array(delta_arr),
        np.array(gamma_arr),
        np.array(vega_arr),
    )


def bs_formula(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = (np.log(S / K) + (r - sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    put_price = K * np.exp(-r * T) * scipy.stats.norm.cdf(-d2) - S * scipy.stats.norm.cdf(-d1)
    delta = -scipy.stats.norm.cdf(-d1)
    gamma = scipy.stats.norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * np.sqrt(T) * scipy.stats.norm.pdf(d1)
    return put_price, delta, gamma, vega


def convergence(S, T, r, sigma):
    steps = [100, 250, 500, 1000]
    P = {}
    for step in steps:
        P[step] = price_counter_ql(S, T, r, sigma, step, is_american=True, calc_greeks=False)

    print(f"Максимальная разность 100-250: {np.max(np.abs(P[100] - P[250])):.6f}")
    print(f"Максимальная разность 250-500: {np.max(np.abs(P[500] - P[250])):.6f}")
    print(f"Максимальная разность 500-1000: {np.max(np.abs(P[1000] - P[500])):.6f}")

    df = pd.DataFrame({
        "100 vs 250": P[100] - P[250],
        "250 vs 500": P[250] - P[500],
        "500 vs 1000": P[500] - P[1000],
    })
    os.makedirs("reference", exist_ok=True)
    df.to_csv("reference/convergence_table_quantlib.csv", index=False, float_format="%.6f")


def dataset(S, T, r, sigma):
    step = 500
    P_full, delta_full, gamma_full, vega_full = price_counter_ql(
        S, T, r, sigma, step, is_american=True, calc_greeks=True
    )

    df = pd.DataFrame({
        "S": S,
        "T": T,
        "r": r,
        "sigma": sigma,
        "put_price": P_full,
        "delta": delta_full,
        "gamma": gamma_full,
        "vega": vega_full,
    })
    os.makedirs("reference", exist_ok=True)
    df.to_csv("reference/american_put_dataset_quantlib.csv", index=False, float_format="%.6f")


def european_put_convergence(S, T, r, sigma):
    step = 500
    P_tree, delta_tree, gamma_tree, vega_tree = price_counter_ql(
        S, T, r, sigma, step, is_american=False, calc_greeks=True
    )
    P_formula, delta_formula, gamma_formula, vega_formula = bs_formula(S, K, T, r, sigma)

    df = pd.DataFrame({
        "put_price": np.abs(P_tree - P_formula),
        "delta": np.abs(delta_tree - delta_formula),
        "gamma": np.abs(gamma_tree - gamma_formula),
        "vega": np.abs(vega_tree - vega_formula),
    })
    os.makedirs("reference", exist_ok=True)
    df.to_csv("reference/european_put_convergence_quantlib.csv", index=False, float_format="%.6f")


#convergence(S, T, r, sigma)
#dataset(S, T, r, sigma)
#european_put_convergence(S, T, r, sigma)
#price_counter_ql(S, T, r, sigma, 500)
def timer_one_point(S, T, r, sigma):
    for step in [500, 32, 64]:
        time_list = []
        batch_size = 1
        start = 0
        for start in range(0, len(S), batch_size):
            end = start + batch_size
            S_b = S[start:end]
            T_b = T[start:end]
            r_b = r[start:end]
            sigma_b = sigma[start:end]
            start_time = time.perf_counter()
            price_counter_ql(S_b, T_b, r_b, sigma_b, step)
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            time_list.append(elapsed_time)
        avg_time = np.mean(time_list)
        print(f"Average time for step {step}: {avg_time:.6f} seconds")  
#timer_one_point(S, T, r, sigma)