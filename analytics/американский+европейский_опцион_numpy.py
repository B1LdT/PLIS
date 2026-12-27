import scipy
import numpy as np
import pandas as pd
from functools import lru_cache
import os
import sys
import matplotlib.pyplot as plt
import time
sys.setrecursionlimit(3000)
K = 1.0

def ask():
    n = input("Сколько точек вы хотите сгенерировать?\n").strip()
    seed = input("Введите seed для генератора случайных чисел\n").strip()
    S, T, r, sigma = generator(int(n), int(seed))
    return S, T, r, sigma
def generator(N, seed):
    sampler = scipy.stats.qmc.LatinHypercube(d=4, seed=seed)
    sample_01 = sampler.random(n=N)
    l_bounds = [0.7, 0.05, 0.0, 0.1]
    u_bounds = [1.3, 2.00, 0.1, 0.6]
    scaled_sample = scipy.stats.qmc.scale(sample_01, l_bounds, u_bounds)
    s_over_k, T, r, sigma = scaled_sample.T
    return s_over_k, T, r, sigma
def price_counter_optimized(S, T, r, sigma, step, option_type,calc_greeks=True):
    #start = time.perf_counter()
    step_size = T / step
    u = np.exp(sigma * np.sqrt(step_size))
    d = 1.0 / u
    p = (np.exp(r * step_size) - d) / (u - d)
    disc = np.exp(-r * step_size)

    j = np.arange(step + 1)[:, None]
    S_layer = S * (u ** j) * (d ** (step - j))
    P_layer = np.maximum(K - S_layer, 0.0)
    for i in range(step - 1, -1, -1):
        P_hold = disc * (p * P_layer[1:] + (1.0 - p) * P_layer[:-1])
        j = np.arange(i + 1)[:, None]
        S_layer = S * (u ** j) * (d ** (i - j))
        if option_type == "american":
            P_layer = np.maximum(K - S_layer, P_hold)
        elif option_type == "european":
            P_layer = P_hold
        if i == 2:
            P_2_0, P_2_1, P_2_2 = P_layer[0], P_layer[1], P_layer[2]
        elif i == 1:
            P_1_0, P_1_1 = P_layer[0], P_layer[1]

    P = P_layer[0]
    if not calc_greeks:
        return P

    delta = (P_1_1 - P_1_0) / (S * u - S * d)
    delta_down = (P_2_1 - P_2_0) / (S - S * d ** 2)
    delta_up = (P_2_2 - P_2_1) / (S * u ** 2 - S)
    gamma = (delta_up - delta_down) / (0.5 * (S * u ** 2 - S * d ** 2))

    dsigma = 1e-3
    vega = (
        price_counter_optimized(S, T, r, sigma + dsigma, step, option_type, calc_greeks=False)
        - price_counter_optimized(S, T, r, sigma - dsigma, step, option_type, calc_greeks=False)
    ) / (2 * dsigma)
    #end = time.perf_counter()
    #elapsed_time = end - start
    #print(f"Generation of dataset took {elapsed_time:.6f} seconds")
    return P, delta, gamma, vega
def price_counter(S, T, r, sigma, step, option_type, calc_greeks=True):
    step_size = T / step
    u = np.exp(sigma * np.sqrt(step_size))
    d = 1.0 / u
    p = (np.exp(r * step_size) - d) / (u - d)
    disc = np.exp(-r * step_size)
    @lru_cache(maxsize=None)
    def recursion(i, j):
        S_copy = S * (u ** j) * (d ** (i - j))
        if i == step:
            return np.maximum(K - S_copy, 0.0)
        P_u = recursion(i + 1, j + 1)
        P_d = recursion(i + 1, j)
        P_hold = disc * (p * P_u + (1.0 - p) * P_d)
        if option_type == "american":
            return np.maximum(K - S_copy, P_hold)
        elif option_type == "european":
            return P_hold
    P = recursion(0, 0)
    if not calc_greeks:
        recursion.cache_clear()
        return P
    delta = (recursion(1, 1) - recursion(1, 0)) / (S * u - S * d)
    delta_down = (recursion(2, 1) - recursion(2, 0)) / (S  - S * d ** 2)
    delta_up = (recursion(2, 2) - recursion(2, 1)) / (S * u ** 2 - S)
    gamma = (delta_up - delta_down) / (0.5 * (S * u ** 2 - S * d ** 2))
    recursion.cache_clear()
    dsigma = 1e-3
    vega = (price_counter(S, T, r, sigma + dsigma, step, option_type, calc_greeks=False) - price_counter(S, T, r, sigma - dsigma, step, option_type, calc_greeks=False)) / (2 * dsigma)
    return P, delta, gamma, vega
def bs_formula(s_over_k, T, r, sigma, save=False):
    d1 = (np.log(s_over_k) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = (np.log(s_over_k) + (r - sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    put_price = K * np.exp(-r * T) * scipy.stats.norm.cdf(-d2) - s_over_k * scipy.stats.norm.cdf(-d1)
    delta = -scipy.stats.norm.cdf(-d1)
    gamma = scipy.stats.norm.pdf(d1) / (s_over_k * sigma * np.sqrt(T))
    vega = s_over_k * np.sqrt(T) * scipy.stats.norm.pdf(d1)
    if save:
        df = pd.DataFrame({
            "S": s_over_k, "T": T, "r": r, "sigma": sigma,
            "put_price": put_price, "delta": delta, "gamma": gamma, "vega": vega
        })
        os.makedirs("reference", exist_ok=True)
        df.to_csv("reference/bs_put_dataset.csv", index=False, float_format="%.6f")
    return put_price, delta, gamma, vega
def convergence(S, T, r, sigma):
    steps = [100, 250, 500, 1000, 1200]
    metrics = ["put_price", "delta", "gamma", "vega"]
    data = {m: {} for m in metrics}
    for step in steps:
        results = price_counter_optimized(S, T, r, sigma, step, "american")
        for m, val in zip(metrics, results):
            data[m][step] = val

    rows = []
    for m in metrics:
        for s1, s2 in zip(steps, steps[1:]):
            col = f"{s1} vs {s2} | {m}"
            diff = np.abs(data[m][s1] - data[m][s2])
            rows.append({
                "output" : col,
                "mean" : np.mean(diff),
                "max" : np.max(diff),
                "99p" : np.percentile(diff, 99),
                "95p" : np.percentile(diff, 95),
            })
    df = pd.DataFrame(rows)
    os.makedirs("reference", exist_ok=True)
    df.to_csv("reference/convergence_table.csv", index=False, float_format="%.6f")
def dataset(S, T, r, sigma, option_type, step=1000, folder="data"):
    batch_size = 1000
    P_list, delta_list, gamma_list, vega_list = [], [], [], []
    for start in range(0, len(S), batch_size):
        end = start + batch_size
        S_b = S[start:end]
        T_b = T[start:end]
        r_b = r[start:end]
        sigma_b = sigma[start:end]
        P_b, d_b, g_b, v_b = price_counter_optimized(S_b, T_b, r_b, sigma_b, step, option_type)
        P_list.append(P_b)
        delta_list.append(d_b)
        gamma_list.append(g_b)
        vega_list.append(v_b)
    P_full = np.concatenate(P_list)
    delta_full = np.concatenate(delta_list)
    gamma_full = np.concatenate(gamma_list)
    vega_full = np.concatenate(vega_list)

    df = pd.DataFrame({
        "S" : S,
        "T": T,
        "r": r,
        "sigma": sigma,
        "put_price": P_full,
        "delta": delta_full,
        "gamma": gamma_full,
        "vega": vega_full,
    })
    os.makedirs(folder, exist_ok=True)
    df.to_csv(f"{folder}/{option_type}_put_dataset.csv", index=False, float_format="%.6f")
def european_put_convergence(S, T, r, sigma):
    step = 500
    P_tree, delta_tree, gamma_tree, vega_tree = price_counter_optimized(S, T, r, sigma, step, "european")
    P_formula, delta_formula, gamma_formula, vega_formula = bs_formula(S, T, r, sigma)
    df = pd.DataFrame({
        "put_price_abs": abs(P_tree - P_formula),
        "delta_abs": abs(delta_tree - delta_formula),
        "gamma_abs": abs(gamma_tree - gamma_formula),
        "vega_abs": abs(vega_tree - vega_formula),
        "put_price_error": abs(P_tree - P_formula) / abs(P_formula),
        "delta_error": abs(delta_tree - delta_formula) / abs(delta_formula),
        "gamma_error": abs(gamma_tree - gamma_formula) / abs(gamma_formula),
        "vega_error": abs(vega_tree - vega_formula) / abs(vega_formula),
    })
    os.makedirs("reference", exist_ok=True)
    df.to_csv("reference/european_put_convergence.csv", index=False, float_format="%.6f")
def price_early_execute(S, T, r, sigma, step):
    step_size = T / step
    u = np.exp(sigma * np.sqrt(step_size))
    d = 1.0 / u
    p = (np.exp(r * step_size) - d) / (u - d)
    disc = np.exp(-r * step_size)
    early_execute = {}
    @lru_cache(maxsize=None)
    def recursion(i, j):
        S_copy = S * (u ** j) * (d ** (i - j))
        if i == step:
            return np.maximum(K - S_copy, 0.0)
        P_u = recursion(i + 1, j + 1)
        P_d = recursion(i + 1, j)
        P_hold = disc * (p * P_u + (1.0 - p) * P_d)
        if (K - S_copy > P_hold):
            early_execute[(i, j)] = True
            return K - S_copy
        else:
            early_execute[(i, j)] = False
            return P_hold
    recursion(0, 0)
    execution_time_list = []
    s_star_list = []
    for i in range(1, step):
        executed_j = [j for j in range(i + 1) if early_execute.get((i, j), False)]
        if executed_j:
            j_star = max(executed_j)
            if j_star < i:
                S_low = S * (u ** j_star) * (d ** (i - j_star))
                S_high = S * (u ** (j_star + 1)) * (d ** (i - (j_star + 1)))
                s_star = (S_low + S_high) / 2
                execution_time = T - step_size * i
                execution_time_list.append(execution_time)
                s_star_list.append(s_star)
    recursion.cache_clear()
    return np.array(s_star_list), np.array(execution_time_list)
def plot_builder():
    params = [
    (0.05, 0.15),
    (0.05, 0.30),
    (0.05, 0.50),
    (0.02, 0.30),
    (0.10, 0.30),
]

    plt.figure(figsize=(9, 5))
    for p in params:
        s_star, execution_time = price_early_execute(1.0, 2.0, p[0], p[1], 500)
        plt.plot(execution_time, s_star, label=f"r={p[0]}, sigma={p[1]}")

    plt.title("Граница досрочного исполнения S*(T)")
    plt.xlabel("T")
    plt.ylabel("S*")
    plt.legend()
    plt.grid(True)
    plt.show()
def s_star_counter(T_b, r_b, sigma_b, step_after_T, steps_before_T):
    total_steps = steps_before_T + step_after_T
    T_0 = T_b * total_steps / step_after_T
    step_size = T_0 / total_steps
    u = np.exp(sigma_b * np.sqrt(step_size))
    d = 1.0 / u
    p = (np.exp(r_b * step_size) - d) / (u - d)
    disc = np.exp(-r_b * step_size)
    early_flags_at_T = {}
    @lru_cache(maxsize=None)
    def recursion(i, j):
        S_copy = 1.0 * (u ** j) * (d ** (i - j))
        if i == total_steps:
            return np.maximum(K - S_copy, 0.0)
        P_u = recursion(i + 1, j + 1)
        P_d = recursion(i + 1, j)
        P_hold = disc * (p * P_u + (1.0 - p) * P_d)
        if i == steps_before_T:
            early_flags_at_T[j] = (K - S_copy) > P_hold
        return np.maximum(K - S_copy, P_hold)
    for j_node in range(steps_before_T + 1):
        recursion(steps_before_T, j_node)
    j_indices = np.arange(steps_before_T + 1)[:, None]
    executed_matrix = np.array([early_flags_at_T[j_node] for j_node in range(steps_before_T + 1)])
    j_star = np.max(np.where(executed_matrix, j_indices, -1), axis=0)
    has_boundary = j_star >= 0
    j_safe = np.maximum(j_star, 0)
    S_low = 1.0 * (u ** j_safe) * (d ** (steps_before_T - j_safe))
    S_high = 1.0 * (u ** (j_safe + 1)) * (d ** (steps_before_T - (j_safe + 1)))
    s_star_batch = np.where(has_boundary, 0.5 * (S_low + S_high), 0.0)
    recursion.cache_clear()
    return s_star_batch
def boundary():
    step = 500
    batch_size = 1000
    s_star_list = []
    try:
        df = pd.read_csv("data/american_put_dataset.csv")
    except FileNotFoundError:
        print("Файл 'data/american_put_dataset.csv' не найден. Пожалуйста, сгенерируйте датасет сначала.")
        return
    S, T, r, sigma = df["S"].values, df["T"].values, df["r"].values, df["sigma"].values
    for start in range(0, len(S), batch_size):
        end = start + batch_size
        T_b = T[start:end]
        r_b = r[start:end]
        sigma_b = sigma[start:end]
        s_star_b = s_star_counter(T_b, r_b, sigma_b, step, 100)
        s_star_list.append(s_star_b)
    s_star_full = np.concatenate(s_star_list)
    df["near_boundary"] = (np.abs(S - s_star_full) < 0.05).astype(int)
    df.to_csv("data/american_put_dataset.csv", index=False, float_format="%.6f")
def timer_one_point(S, T, r, sigma, type_option):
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
            price_counter_optimized(S_b, T_b, r_b, sigma_b, step, type_option)
            end_time = time.perf_counter()
            elapsed_time = end_time - start_time
            time_list.append(elapsed_time)
        avg_time = np.mean(time_list)
        print(f"Average time for step {step}: {avg_time:.6f} seconds")
def convergence_between_numpy_and_quantlib():
    try:
        df_ql = pd.read_csv("reference/american_put_dataset_quantlib.csv")
    except FileNotFoundError:
        print("Файл 'reference/american_put_dataset_quantlib.csv' не найден. Пожалуйста, сгенерируйте датасет сначала.")
        return
    S, T, r, sigma = df_ql["S"].values, df_ql["T"].values, df_ql["r"].values, df_ql["sigma"].values
    T_aligned = np.maximum(1, np.round(T * 365)) / 365.0

    price_np, delta_np, gamma_np, vega_np = price_counter_optimized(S, T_aligned, r, sigma, step=500, option_type="american", calc_greeks=True)
    outputs_np = [price_np, delta_np, gamma_np, vega_np]
    outputs = ["put_price", "delta", "gamma", "vega"]
    rows = []
    big_df = pd.DataFrame({})
    for i, col in enumerate (outputs):
        diff = np.abs(outputs_np[i] - df_ql[col].values)
        big_df[f"{col}"] = diff
        rows.append({
            "output" : col,
            "mean" : np.mean(diff),
            "max" : np.max(diff)
        })
    transposed_rows = list(zip(*rows))
    small_df = pd.DataFrame(rows)
    price_sus = big_df["put_price"][big_df["put_price"] > 0.001]
    delta_sus = big_df["delta"][big_df["delta"] > 0.01]
    gamma_sus = big_df["gamma"][big_df["gamma"] > 0.01]
    vega_sus = big_df["vega"][big_df["vega"] > 0.01]
    sus_df = pd.DataFrame({
        "S" : df_ql["S"],
        "T" : df_ql["T"],
        "T_aligned" : T_aligned,
        "r" : df_ql["r"],
        "sigma" : df_ql["sigma"],
        "price_sus" : price_sus,
        "delta_sus" : delta_sus,
        "gamma_sus" : gamma_sus,
        "vega_sus" : vega_sus,
    })
    cols_sus = ["price_sus", "delta_sus", "gamma_sus", "vega_sus"]
    sus_df = sus_df.dropna(subset=cols_sus, how="all")
    os.makedirs("convergence", exist_ok=True)
    sus_df.to_csv("convergence/numpy_quantlib_convergence_suspicious.csv", index=False, float_format="%.6f")
    big_df.to_csv("convergence/numpy_quantlib_convergence.csv", index=False, float_format="%.6f")
    small_df.to_csv("convergence/numpy_quantlib_convergence_summary.csv", index=False, float_format="%.6f")
def is_match():
    try:
        learn = pd.read_csv("reference/american_put_dataset.csv")
        test = pd.read_csv("data/american_put_dataset.csv")
    except FileNotFoundError:
        print("Файл 'reference/american_put_dataset.csv' или 'data/american_put_dataset.csv' не найден. Пожалуйста, сгенерируйте датасет сначала.")
        return
    counter = 0
    flag = True
    for i in range(len(learn["put_price"])):
        for j in range(len(test["put_price"])):
            if learn["S"][i] == test["S"][j] and learn["T"][i] == test["T"][j] and learn["r"][i] == test["r"][j] and learn["sigma"][i] == test["sigma"][j]:
                print(f"совпадающие точки в строках {i} в обучающем и {j} тестовом")
                counter+=1
                flag = False
    if flag == False:
        print(f"датасеты имеют {counter} общих точек")
    else:
        print("датасеты различаются")

while True:
    input_choice = input("Что вы хотите сделать?\n1 - сгенерировать датасет\n"
    "2 - проверить сходимость на 100, 250, 500, 1000, 1200 шагах\n"
    "3 - проверить сходимость биноминального дерева к формуле Блэка-Шоулза\n" \
    "4 - построить границу досрочного исполнения\n" \
    "5 - посчитать время подсчета одной точки для 500, 32, 64 шагов\n"
    "6 - построить график границы досрочного исполнения для разных параметров\n"
    "7 - сравнить расчет на numpy и quantlib\n"
    "8 - проверить не совпадают ли точки обучающего и тестового датасетов\n"
    "0 - выйти\n").strip()
    match input_choice:
        case "1":
            input_choice_2 = input("Какой датасет вы хотите сгенерировать?\n1 - датасет для американского опциона\n2 - датасет для европейского опциона\n").strip()
            match input_choice_2:
                case "1":
                    dataset_kind = input("Какой это датасет?\n1 - обучающий (data/)\n2 - тестовый (reference/)\n").strip()
                    match dataset_kind:
                        case "1":
                            folder = "data"
                        case "2":
                            folder = "reference"
                        case _:
                            continue
                    step = int(input("На сколько шагов построить дерево?\n").strip())
                    S, T, r, sigma = ask()
                    dataset(S, T, r, sigma, "american", step, folder)
                case "2":
                    input_choice_3 = input("Через биноминальное дерево или формулу Блэка-Шоулза?\n1 - биномиальное дерево\n2 - формула Блэка-Шоулза\n").strip()
                    match input_choice_3:
                        case "1":
                            dataset_kind = input("Какой это датасет?\n1 - обучающий (data/)\n2 - тестовый (reference/)\n").strip()
                            match dataset_kind:
                                case "1":
                                    folder = "data"
                                case "2":
                                    folder = "reference"
                                case _:
                                    continue
                            step = int(input("На сколько шагов построить дерево?\n").strip())
                            S, T, r, sigma = ask()
                            dataset(S, T, r, sigma, "european", step, folder)
                        case "2":
                            S, T, r, sigma = ask()
                            bs_formula(S, T, r, sigma, False)
        case "2":
            S, T, r, sigma = ask()
            convergence(S, T, r, sigma)
        case "3":
            S, T, r, sigma = ask()
            european_put_convergence(S, T, r, sigma)
        case "4":
            boundary()
        case "5":
            S, T, r, sigma = ask()
            type_option = input("Какой тип опциона?\n1 - американский\n2 - европейский\n").strip()
            match type_option:
                case "1":
                    timer_one_point(S, T, r, sigma, "american")
                case "2":
                    timer_one_point(S, T, r, sigma, "european")
        case "6":
            plot_builder()
        case "7":
            convergence_between_numpy_and_quantlib()
        case "8":
            is_match()
        case "0":
            break
        case _:
            continue
#generator(50000)
#convergence(S, T, r, sigma)
#dataset(S, T, r, sigma)
#european_put_convergence(S, T, r, sigma)
#plot_builder()
#boundary()
#timer_one_point(S, T, r, sigma)
#bs_formula(S, T, r, sigma)
#price_counter_optimized(S, T, r, sigma, 500)