import numpy as np
usecols = [i for i in range(4, 8)]
eu_dataset_bs = np.loadtxt("reference/bs_put_dataset.csv", delimiter=",", skiprows=1, usecols=usecols)
na_dataset = np.loadtxt("reference/american_put_dataset.csv", delimiter=",", skiprows=1, usecols=usecols)
eu_dataset_tree = np.loadtxt("reference/european_put_dataset.csv", delimiter=",", skiprows=1, usecols=usecols)
eu_price_bs = eu_dataset_bs[:, 0]
eu_price_tree = eu_dataset_tree[:, 0]
na_price = na_dataset[:, 0]
#исправлено сравнение цен путов
if np.all(na_price - eu_price_tree >= 0):
    print("американский опцион, посчитанный на дереве дороже европейского, посчитанного на дереве, - ок")
else:
    print("американский опцион, посчитанный на дереве не всегда дороже европейского, посчитанного на дереве, - не ок")
count = np.sum(na_price < eu_price_bs)
print(f"американский опцион, посчитанный на дереве дешевле европейского, посчитанного по формуле Блека-Шоулза в {count} точках")

if np.all(eu_dataset_bs[:, 1] <= 0) and np.all(eu_dataset_bs[:, 1] >= -1) and np.all(eu_dataset_bs[:, 2] >= 0) and np.all(eu_dataset_bs[:, 3] >= 0):
    print("все греки европейского опциона на формуле в допустимых диапазонах - ок")
else:
    print("есть греки европейского опциона на формуле вне допустимых диапазонов - не ок")

if np.all(eu_dataset_tree[:, 1] <= 0) and np.all(eu_dataset_tree[:, 1] >= -1) and np.all(eu_dataset_tree[:, 2] >= 0) and np.all(eu_dataset_tree[:, 3] >= 0):
    print("все греки европейского опциона на дереве в допустимых диапазонах - ок")
else:
    print("есть греки европейского опциона на дереве вне допустимых диапазонов - не ок")

if np.all(na_dataset[:, 1] <= 0) and np.all(na_dataset[:, 1] >= -1) and np.all(na_dataset[:, 2] >= 0) and np.all(na_dataset[:, 3] >= 0):
    print("все греки американского опциона в допустимых диапазонах - ок")
else:
    print("есть греки американского опциона вне допустимых диапазонов - не ок")
na_quantlib_dataset = np.loadtxt("reference/american_put_dataset_quantlib.csv", delimiter=",", skiprows=1, usecols=usecols)
na_quantlib_price = na_quantlib_dataset[:, 0]
#исправлена логика сравнения греков 
if np.all(np.abs(na_quantlib_price - na_price < 1e-3)):
    print("QuantLib и numpy сходятся - ок")
else:
    print("QuantLib и numpy не сходятся - не ок")
