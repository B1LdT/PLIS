# PLIS — аппаратное ускорение нейросетевой оценки опционов и греков на ПЛИС (Zynq-7000)

Учебный проект НИЯУ МИФИ по сквозной реализации нейросетевого аппроксиматора цены пут-опционов и четырёх величин (`price`, `delta`, `gamma`, `vega`) на ПЛИС **AMD / Xilinx Zynq-7000 `xc7z020clg400-1`**: от генерации и перекрёстной верификации эталонных датасетов (CRR / QuantLib / Блэк–Шоулз) до обучения MLP-моделей, послойного квантирования, синтеза в `hls4ml` / Vitis HLS, C/RTL co-simulation и трассировки в Vivado на частоте **200 МГц**.

* [Папка с внешними материалами на Google Drive](https://drive.google.com/drive/folders/1TB5TA0qRn7E2omxAlFz6ihVAKzkJsAvw?usp=sharing)

---

## 1. Целевая платформа и ограничения

| Параметр | Значение |
| :--- | :--- |
| **ПЛИС** | AMD / Xilinx Zynq-7000 `xc7z020clg400-1` (`220` DSP48E1, `53 200` LUT, `106 400` FF, `140` `BRAM_36K` / `280` `BRAM_18K`) |
| **Целевая частота** | `200 МГц` (период такта `5.000 нс`, Vivado Out-of-Context) |
| **Бюджет задержки** | Строго `< 1 мкс` на один вектор (`< 200` тактов при `200 МГц`) |
| **Пороги точности** | При страйке $K = 1$: `price <= 0.001`, `delta <= 0.010` (для американского пута — по MAE; `gamma` и `vega` фиксируются) |
| **Интерфейс IP-ядра** | Потоковый `AXI4-Stream` (`io_type='io_stream'`) |
| **Рабочие диапазоны** | $S/K \in [0.7, 1.3]$, $T \in [0.05, 2.0]$ лет, $r \in [0.0, 0.1]$, $\sigma \in [0.1, 0.6]$ |
| **Инструменты** | Python 3.10+, NumPy / SciPy / Pandas / QuantLib, Keras 3 (`torch`), `hls4ml 1.0.0`, Vitis HLS 2025.2, `xsim`, Vivado 2025.2 |

> **Важно про порядок признаков и нормировку:**
> * **Европейский пут (`eu_put/`):** порядок входов **`s_over_k, T, r, sigma`**, Z-стандартизация выполняется **снаружи** IP-ядра по `scaler.json`.
> * **Американский пут (`american_put/`, `final/`, `us_put/`):** модель принимает входы в порядке **`S, T, sigma, r`** (масштабирование **встроено в веса**), тогда как в CSV-датасетах ставка идёт перед волатильностью (`S,T,r,sigma`). Всегда выбирайте столбцы по имени (`--input-cols S,T,sigma,r`).

---

## 2. Сквозной пайплайн

```text
1. Аналитика (analytics/)
   LHS-сэмплинг → биномиальное дерево CRR (NumPy) + QuantLib + Блэк–Шоулз
   → проверка сходимости, разметка границы досрочного исполнения S*(T)

2. Обучение MLP (american_put/ → final/)
   Перебор 7 архитектур → отбор 32×32 и 64×64 → дообучение на 100 000 примерах (70/15/15)

3. Перенос на ПЛИС (make_ip.py, norm.py, eu_put/, us_put/)
   Профилирование диапазонов → послойное квантирование ap_fixed (per_layer YAML)
   → hls4ml (io_stream, Strategy=Resource) → C-симуляция → Vitis HLS → xsim C/RTL cosim
   → Vivado OOC Place & Route (200 МГц) → экспорт IP-блоков
```

---

## 3. Основные результаты

### 3.1. Аналитические и численные эталоны (`analytics/`)

* **Сходимость дерева CRR** (`analytics/reference/convergence_table.csv`, 1 000 точек):
  * `N = 500` vs `1000`: `put_price` mean = `0.000025`, max = `0.000168` (`99p = 0.000115`);
  * `N = 1000` vs `1200`: `put_price` mean = `0.000013`, max = `0.000100` (`99p = 0.000074`).
* **Перекрёстная проверка NumPy vs QuantLib** (с выравниванием срока `T_aligned`, `analytics/convergence/numpy_quantlib_convergence_aligned_summary.csv`):
  * `put_price`: mean = `0.000003`, max = `0.000485`;
  * `delta`: mean = `0.000004`, max = `0.000686`.

### 3.2. Европейский пут на ПЛИС (`eu_put/`)

Обученная модель `4 -> 16 -> 4` с послойной разрядностью (`eu_put/model/per_layer.yaml`, `ReuseFactor = 1`, отчёт Vitis HLS `200 МГц`):

* **Точность (MAX):** `price = 0.000697` (порог `<= 0.001` ✓), `delta = 0.001384` (порог `<= 0.010` ✓);
* **Ресурсы и задержка:** `124` DSP (`56.4%`), `4 093` LUT (`7.7%`), `9 614` FF (`9.0%`), `24` `BRAM_18K` (`8.6%`), `Latency = 24` такта (`120 нс`), `II = 15` тактов, `Est. Clock = 3.637 нс`.

### 3.3. Финальные ML-модели американского пута (`final/`, Float32)

Ошибки на объединённом тесте из `15 000` примеров (`final/results.csv`, строки `subset=combined`, `stage=after`; формат `MAE / Max`):

| Выход | `relu32x32` (1 348 параметров, эпоха 265) | `relu64x64` (4 740 параметров, эпоха 300) |
| :--- | :---: | :---: |
| **`price`** *(MAE ≤ 0.001)* | `0.000820 / 0.005788` ✓ | `0.000596 / 0.004921` ✓ |
| **`delta`** *(MAE ≤ 0.010)* | `0.005896 / 0.070931` ✓ | `0.004777 / 0.072962` ✓ |
| **`gamma`** | `0.073335 / 7.798157` | `0.063892 / 7.652964` |
| **`vega`** | `0.005693 / 0.089018` | `0.004655 / 0.086146` |

*(Файлы `final/relu32x32.keras` и `final/relu64x64.keras` соответствуют финальным моделям Этапа 4, на которых выполнены аппаратные прогоны в `us_put/`.)*

### 3.4. Финальные сборки американского пута на ПЛИС (Этап 4, `200 МГц`)

Все три финальных кандидата прошли проверку переполнений (`overflow_ok = True`), C/RTL co-simulation в `xsim` (`Verilog | Pass`, `SHA-256` ✓) и полностью закрыли тайминги **`200 МГц`** после Place & Route в Vivado 2025.2 (Out-of-Context, `xc7z020clg400-1`). Метрики точности ниже — на тестовой выборке из `1 000` точек (`us_put/fpga/reports/summary_all_runs.csv`):

| Характеристика | `relu32x32_final_rf8` (`RF = 4/8/8`) | `relu64x64_final_rf32_opt` (`RF = 4/32/32`) | `relu64x64_final_rf64_clk4` (`RF = 4/64/64`, HLS `4.0 нс`) |
| :--- | :---: | :---: | :---: |
| **Setup `WNS` / `TNS`** | **`+0.112 нс` / `0.000`** ✓ | **`+0.019 нс` / `0.000`** ✓ | **`+0.009 нс` / `0.000`** ✓ |
| **Hold `WHS` / `Fmax`** | `+0.098 нс` / `204.58 МГц` | `+0.098 нс` / `200.76 МГц` | `+0.098 нс` / `200.36 МГц` |
| **DSP48E1** (из `220`) | `176` (`80.00%`) | `200` (`90.91%`) | **`132` (`60.00%`)** |
| **LUT** (из `53 200`) | **`10 010` (`18.82%`)** | `15 724` (`29.56%`) | `13 450` (`25.28%`) |
| **FF** (из `106 400`) | **`20 691` (`19.45%`)** | `32 125` (`30.19%`) | `27 543` (`25.89%`) |
| **BRAM Tile** (из `140`) | **`7.0` (`5.00%`)** | `35.5` (`25.36%`) | `20.0` (`14.29%`) |
| **On-Chip Power (`T_j`)** | **`1.103 W` (`37.7 °C`)** | `1.759 W` (`45.3 °C`) | `1.263 W` (`39.6 °C`) |
| **Latency** (`5.0 нс`) | **`33–34` такта (`170 нс`)** | `56–57` тактов (`285 нс`) | `88–89` тактов (`445 нс`) |
| **II / Throughput** | **`21–22` / `9.091 млн/с`** | `44–45` / `4.444 млн/с` | `76–77` / `2.597 млн/с` |
| **`price` MAE** *(quant)* | `0.000784` *(`0.000016`)* ✓ | **`0.000569`** *(`0.000031`)* ✓ | **`0.000569`** *(`0.000031`)* ✓ |
| **`delta` MAE** *(quant)* | `0.006241` *(`0.000046`)* ✓ | **`0.004912`** *(`0.000056`)* ✓ | **`0.004912`** *(`0.000056`)* ✓ |
| **`gamma` / `vega` MAE** | `0.089967` / `0.005319` | `0.075609` / `0.004264` | `0.075609` / `0.004264` |

* **`relu32x32_final_rf8`** — минимальная задержка (`170 нс`, в **5.9×** быстрее бюджета `1 мкс`), максимальная пропускная способность (`9.091 млн/с`), минимум BRAM (`7.0`), LUT/FF (`~19%`) и мощности (`1.103 W`).
* **`relu64x64_final_rf32_opt`** — лучшая точность при задержке `285 нс` (`4.444 млн/с`), но с высокой загрузкой DSP (`90.91%`), `35.5` BRAM и питанием `1.759 W`.
* **`relu64x64_final_rf64_clk4`** — та же точность `64×64` на `200 МГц` при экономичной загрузке DSP (`60.00%`), `20.0` BRAM и мощности `1.263 W` (задержка `445 нс`, в **2.25×** быстрее бюджета `1 мкс`).

Полная сводка по всем 4 этапам (14 прогонов Vivado OOC и 30 конфигураций квантизации) доступна в [us_put/README.md](us_put/README.md), [us_put/fpga/REPORT.md](us_put/fpga/REPORT.md) и [us_put/fpga/reports/README.md](us_put/fpga/reports/README.md).

---

## 4. Структура репозитория

```text
PLIS/
├── analytics/                      # Генерация и верификация датасетов (CRR / QuantLib / БШ)
│   ├── README.md                   # Документация скриптов, меню CLI и особенностей сходимости
│   ├── Отчет.docx                  # Текстовый отчёт по аналитике и проверке эталонов
│   ├── американский+европейский_опцион_numpy.py
│   ├── реализация на quantlib.py
│   ├── формула_блэка_шоулза.py
│   ├── data_analysis.py            # Автопроверки диапазонов и неравенств по эталонам
│   ├── data/                       # Обучающая выборка с разметкой near_boundary
│   ├── reference/                  # Эталонные CSV (CRR, QuantLib, БШ) и таблицы сходимости
│   └── convergence/                # Сверка NumPy vs QuantLib (включая aligned и suspicious)
├── american_put/                   # Перебор 7 архитектур MLP для американского пута (ветка ml)
│   ├── README.md                   # Инструкция по обучению и сводная таблица 7 моделей
│   ├── american_put_dataset.csv    # Датасет 50 000 строк
│   ├── american_put_report.pdf     # Отчёт по экспериментам
│   ├── results.csv                 # Результаты прогона (56 режимов)
│   ├── requirements.txt            # Зависимости (keras, torch, numpy, h5py, jupyterlab)
│   ├── train_models.ipynb          # Ноутбук обучения
│   ├── test_models.ipynb           # Ноутбук тестирования
│   └── model/best_by_architecture/ # Лучшие .keras и разборы .md для 7 архитектур
├── final/                          # Финальные дообученные модели американского пута (Этап 4)
│   ├── README.md                   # Быстрый запуск инференса и итоговые метрики
│   ├── finetuning_report.pdf       # Отчёт о дообучении
│   ├── results.csv                 # Метрики до/после дообучения
│   ├── relu32x32.keras             # Финальная модель 4 → 32 → 32 → 4
│   └── relu64x64.keras             # Финальная модель 4 → 64 → 64 → 4
├── eu_put/                         # Аппаратная реализация европейского пута на ПЛИС
│   ├── README.md                   # Постановка задачи, договорённости и результаты 4→16→4
│   ├── fpga/quant_table.csv        # Таблица квантизации
│   └── model/per_layer.yaml        # Послойный конфиг hls4ml
├── us_put/                         # Аппаратная реализация американского пута (Этапы 1–4)
│   ├── README.md                   # Сводка всех этапов и точные команды воспроизведения
│   ├── fpga/
│   │   ├── REPORT.md               # Подробный технический отчёт по ПЛИС
│   │   ├── quant_table*.csv        # Таблицы квантизации по этапам
│   │   ├── timing.xdc              # Ограничение тактового сигнала 200 МГц
│   │   ├── vivado_ooc*.tcl         # Tcl-скрипты Vivado OOC (вкл. opt и fanout replication)
│   │   └── reports/                # Отчёты HLS/cosim/Vivado, summary_all_runs.csv,
│   │                               # quant_sweep_all.csv, hls_predictions.csv, sweeps/
│   └── model/per_layer*.yaml       # Послойные конфиги hls4ml (24×18)
├── make_ip.py                      # Скрипт профилирования, hls4ml, C-sim, HLS synth, cosim, export
├── norm.py                         # Вспомогательная Z-стандартизация для европейского пута
├── .gitignore                      # Игнорирование проектов hls/, Vivado, логов и временных файлов
└── README.md                       # Этот файл
```

---

## 5. Быстрый старт

### Аналитика и генерация датасетов

```bash
cd analytics
pip install numpy pandas scipy matplotlib QuantLib
python "американский+европейский_опцион_numpy.py"
python data_analysis.py
```

Подробнее (включая запуск `реализация на quantlib.py` и `формула_блэка_шоулза.py`): [analytics/README.md](analytics/README.md).

### Инференс финальных моделей (Python)

```bash
pip install keras==3.15.1 torch numpy
```

```python
import os
os.environ["KERAS_BACKEND"] = "torch"

import keras
import numpy as np

model = keras.models.load_model("final/relu64x64.keras", compile=False)
x = np.array([[1.0, 0.5, 0.2, 0.05]], dtype="float32")  # [S/K, T, sigma, r]
price, delta, gamma, vega = model.predict(x, verbose=0)[0]
print(price, delta, gamma, vega)
```

Обучение и сравнение всех 7 архитектур: [american_put/README.md](american_put/README.md) (зависимости: [american_put/requirements.txt](american_put/requirements.txt)).

### Воспроизведение синтеза и трассировки ПЛИС (из корня репозитория)

* **Европейский пут (`eu_put/`):** подробная инструкция с `norm.py` и `make_ip.py` — в [eu_put/README.md](eu_put/README.md).
* **Американский пут (пример для финальной `final/relu32x32.keras`, `RF = 4/8/8`):**

```bash
python make_ip.py \
  --model final/relu32x32.keras \
  --points <путь_к_test_csv> \
  --input-cols S,T,sigma,r \
  --per-layer us_put/model/per_layer_relu32x32_maxerr.yaml \
  --reuse 8 --strategy Resource --clock-ns 5.0 \
  --out hls/relu32x32_final_rf8 \
  --table us_put/fpga/quant_table_final.csv --append \
  --no-profile --synth --cosim --export \
  --pred-out hls/relu32x32_final_rf8/hls_predictions.csv \
  --save-reports us_put/fpga/reports/relu32x32_final_rf8

vivado -mode batch -source us_put/fpga/vivado_ooc.tcl \
  -tclargs hls/relu32x32_final_rf8/prj_per_layer/myproject_prj/solution1/impl/verilog \
  us_put/fpga/reports/relu32x32_final_rf8 5.000
```

Полные команды для `relu64x64_final_rf32_opt`, `relu64x64_final_rf64_clk4` и шаблоны для новых моделей приведены в [us_put/README.md](us_put/README.md). *(В качестве `<путь_к_test_csv>` передаётся тестовая выборка формата `S,T,r,sigma,put_price,delta,gamma,vega`; локальные тестовые выгрузки и артефакты Этапа 3 в git не хранятся — см. также [analytics/reference/](analytics/reference/) и [Google Drive](https://drive.google.com/drive/folders/1TB5TA0qRn7E2omxAlFz6ihVAKzkJsAvw?usp=sharing).)*

---

## 6. Документация по разделам

* Аналитика (CRR, QuantLib, Блэк–Шоулз): [analytics/README.md](analytics/README.md) · [analytics/Отчет.docx](analytics/Отчет.docx)
* Исследование архитектур ML: [american_put/README.md](american_put/README.md) · [american_put/american_put_report.pdf](american_put/american_put_report.pdf)
* Финальные модели ML: [final/README.md](final/README.md) · [final/finetuning_report.pdf](final/finetuning_report.pdf) · [final/results.csv](final/results.csv)
* ПЛИС — европейский пут: [eu_put/README.md](eu_put/README.md) · [eu_put/fpga/quant_table.csv](eu_put/fpga/quant_table.csv)
* ПЛИС — американский пут (Этапы 1–4): [us_put/README.md](us_put/README.md) · [us_put/fpga/REPORT.md](us_put/fpga/REPORT.md) · [us_put/fpga/reports/README.md](us_put/fpga/reports/README.md)
* Сводные таблицы данных для графиков: [summary_all_runs.csv](us_put/fpga/reports/summary_all_runs.csv) · [quant_sweep_all.csv](us_put/fpga/reports/quant_sweep_all.csv)
