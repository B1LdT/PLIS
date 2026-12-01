import numpy as np
usecols = [i for i in range(4, 8)]
eu_dataset = np.loadtxt("reference/bs_put_dataset.csv", delimiter=",", skiprows=1, usecols=usecols)
na_dataset = np.loadtxt("reference/american_put_dataset.csv", delimiter=",", skiprows=1, usecols=usecols)
eu_price = eu_dataset[:, 0]
na_price = na_dataset[:, 0]
if np.all(na_price - eu_price) >= 0:
    print("американский опцион дороже европейского - ок")
else:
    print("американский опцион не всегда дороже европейского - не ок")
if np.all(eu_dataset[:, 1] <= 0) and np.all(eu_dataset[:, 1] >= -1) and np.all(eu_dataset[:, 2] >= 0) and np.all(eu_dataset[:, 3] >= 0):
    print("все греки европейского опциона в допустимых диапазонах - ок")
else:
    print("есть греки европейского опциона вне допустимых диапазонов - не ок")

if np.all(na_dataset[:, 1] <= 0) and np.all(na_dataset[:, 1] >= -1) and np.all(na_dataset[:, 2] >= 0) and np.all(na_dataset[:, 3] >= 0):
    print("все греки американского опциона в допустимых диапазонах - ок")
else:
    print("есть греки американского опциона вне допустимых диапазонов - не ок")
na_quantlib_dataset = np.loadtxt("reference/american_put_dataset_quantlib.csv", delimiter=",", skiprows=1, usecols=usecols)
na_quantlib_price = na_quantlib_dataset[:, 0]
if np.all(na_quantlib_price - na_price) >= 0:
    print("QuantLib и numpy сходятся - ок")
else:
    print("QuantLib и numpy не сходятся - не ок")
