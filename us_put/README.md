# Реализация нейросети американского пут-опциона на ПЛИС (Zynq-7000)

Подробная сводка проделанной работы по переносу моделей американского пут-опциона на ПЛИС (`xc7z020clg400-1`): методика квантизации, оптимизации под архитектуру `DSP48E1`, закрытие таймингов на **200 МГц**, полные таблицы результатов и инструкции по воспроизведению.

> **Текущий статус (20.12.2026):** полностью прогнаны и подтверждены в `hls4ml` + Vitis HLS 2025.2 + C/RTL co-simulation (`xsim`) + Vivado 2025.2 (Out-of-Context) **четыре этапа**: предварительная модель `relu32x32` (1 348 параметров), обновлённые модели из `american_put_models` (`relu32x32_new`, `relu64x64`), модели снижения максимальных ошибок **`us_put/max_errors_models`** (`relu32x32`, `relu64x64`) и финальные дообученные модели **`us_put/american_put_final`** (`relu32x32`, `relu64x64`, `100 000` обучающих примеров, все три финальные сборки — `rf8`, `rf32_opt`, `rf64_clk4` — **полностью закрывают `200 МГц`**).

---

## 1. Задача, целевая платформа и ограничения

Аппаратное IP-ядро вычисляет цену американского пут-опциона и три грека по нормированным к страйку ($K = 1$) входам:

* **Кристалл:** AMD / Xilinx Zynq-7000 `xc7z020clg400-1` (`220` DSP48E1, `53 200` LUT, `106 400` FF, `140` блоков `BRAM_36K` / `280` `BRAM_18K`).
* **Целевая частота и задержка:** **`200 МГц`** (период такта `5.000 нс`), время расчёта одного вектора — строго **`< 1 мкс`** (`< 200` тактов).
* **Рабочие пороги точности:** `MAE(price) <= 0.001`, `MAE(delta) <= 0.010`; ошибки по `gamma` и `vega` (и `RMSE` / `Max Error` по всем 4 выходам) фиксируются.
* **Порядок входов модели:** `S` ($S/K \in [0.7, 1.3]$), `T` ($[0.05, 2.0]$), `sigma` ($[0.1, 0.6]$), `r` ($[0.0, 0.1]$).
  * *Важно:* в исходном CSV-датасете (`us_put_testdataset.csv`) ставка стоит **перед** волатильностью (`S,T,r,sigma`), поэтому в `make_ip.py` столбцы выбираются явно по имени (`--input-cols S,T,sigma,r`).
* **Порядок выходов модели:** `price`, `delta`, `gamma`, `vega`.
* **Нормировка входов:** во всех проверенных моделях `american_put_models` масштабирование встроено внутрь сети (внешняя стандартизация не требуется; если в новой модели оно будет вынесено наружу, `make_ip.py` поддерживает `--scaler <scaler.json>`).
* **Интерфейс:** потоковый `AXI4-Stream` (`io_type='io_stream'`) — позволяет подключать ядро к DMA в Zynq и избегает нехватки физических выводов корпуса.
* **Инструменты:** `hls4ml 1.0.0`, `Vitis HLS 2025.2`, `xsim`, `Vivado 2025.2`.

---

## 2. Что было сделано: сквозной пайплайн и ключевые инженерные решения

Весь маршрут автоматизирован скриптом [../make_ip.py](../make_ip.py) и тремя Tcl-скриптами для Vivado в `fpga/`:

1. **Профилирование диапазонов и проверка переполнений.** Перед выбором разрядности снимаются фактические минимумы и максимумы весов, смещений, аккумуляторов и линейных выходов слоёв (до и после ReLU). Это исключает «тихое» переполнение в `ap_fixed<W, I>`. Автоматический флаг `overflow_ok` в CSV фиксирует отсутствие переполнений на всех тестовых точках.
2. **Поиск границы по сетке единой разрядности (`ap_fixed<W, I>`).** Прогоны в C-симуляции (`Strategy = Resource`) показали, что при `I <= 6` на всех моделях ломается второй скрытый слой (его линейный выход **до ReLU** уходит ниже `-32`, см. ниже), а при `I = 7` форматы уже `<20,7>` не добирают точность по цене.
3. **Асимметричная послойная разрядность `24×18` под `DSP48E1`.** Аппаратный умножитель `DSP48E1` в Zynq-7000 имеет размер `25×18` бит. Вместо единого `ap_fixed<24,7>` на всё (который требовал по 2 DSP на умножение и не тянул 200 МГц) мы применили схему `per_layer`:
   * **Веса:** `24` бита с точным подбором целой части по слоям (`I = 5` или `6`).
   * **Активации на входе умножителей** (`input_layer_*`, `*_relu`): сужены до **`18` бит** (`<18,3>` / `<18,4>`). Это сократило расход с 2 до **1 `DSP48E1` на умножение** и сжало межслойные FIFO (для `32×32` — с `768` до `576` бит).
   * **Выход второго скрытого слоя до ReLU:** оставлен в **`ap_fixed<22,7>`**, чтобы без переполнения покрыть глубокие отрицательные значения (`-46.64` ... `-48.71`).
   * **Аккумуляторы:** `32` бита (`<32,10>` / `<32,11>`).
4. **Устранение узкого места `rf_gt_nin` на входном слое (`ReuseFactor: 4`).** Поскольку у сети всего `n_in = 4` входа, при общем `ReuseFactor > 4` `hls4ml` переводит первый слой на шаблон `dense_resource_rf_gt_nin_rem0` с критическим путём `10.516 нс` (~`95 МГц`). Фиксация `ReuseFactor: 4` на первом слое переключает его на `dense_resource_rf_leq_nin` (`5.356 нс` в HLS) и открывает дорогу к честным **`200 МГц`**.
5. **Синтез Vitis HLS и C/RTL co-simulation (`xsim`).** Для финальных кандидатов выполнены полный синтез (с оценкой ресурсов, `Latency`, `II` и `est_clock_ns`) и RTL-со-симуляция на `1 000` точках `us_put_testdataset.csv` с **побайтовой сверкой `SHA-256`** файлов `csim_results.log` и `rtl_cosim_results.log` (во всех четырёх новых прогонах — `Verilog | Pass`, совпадение `True`).
6. **Имплементация в Vivado 2025.2 в режиме Out-of-Context (OOC).** Изолированное ядро `myproject` проходит `synth_design -mode out_of_context` → `opt_design` → `place_design` → `phys_opt_design` → `route_design` с ограничением `create_clock -period 5.000 -name ap_clk [get_ports ap_clk]`. Режим OOC убирает фиктивные задержки буферов ввода-вывода (`IBUF`/`OBUF`) и даёт реальные значения `WNS`, `WHS`, ресурсов и энергопотребления.
7. **Оптимизация high-fanout и защита от пропажи `*.dat`.** Для крупных моделей `relu64x64` дополнительно разработаны:
   * [fpga/vivado_ooc_opt.tcl](fpga/vivado_ooc_opt.tcl) — `-fanout_limit 100`, `ExtraNetDelay_high`, `AggressiveFanoutOpt`, `Explore` и жёсткая проверка наличия `*.dat`;
   * [fpga/vivado_ooc_fanout_opt.tcl](fpga/vivado_ooc_fanout_opt.tcl) — прицельная репликация high-fanout регистров мультиплексора (`MAX_FANOUT 32` + `phys_opt_design -force_replication_on_nets`) и копирование исходников в изолированную папку `_src` (с автоматическим fallback в `syn/verilog/*.dat`), так как Vivado 2025.2 периодически удаляет `*.dat` прямо из `impl/verilog` (что молча обнуляет ROM весов и сбрасывает `BRAM` в `0`).

---

## 3. Этап 1 (предварительная модель `relu32x32`, `1 348` параметров)

Архитектура: `4 → 32 (ReLU) → 32 (ReLU) → 4 (Linear)`. Тестовый набор: `1 000` точек `us_put_testdataset.csv`. Полная таблица из 13 конфигураций: [fpga/quant_table.csv](fpga/quant_table.csv), конфиг: [model/per_layer.yaml](model/per_layer.yaml).

* **Базовая `float32`-модель:** `MAE(price) = 0.001014` (на грани порога `0.001`), `MAE(delta) = 0.006457` (✓), `MAE(gamma) = 0.066633`, `MAE(vega) = 0.005110`.
* **Профилирование на 50 000 примерах:** `input_layer_1` `[0.000005, 1.999245]` (`I=3`); `dense_3` веса до `26.64` (`I=6`), выход `[-3.67, 3.47]` (`I=3`); `dense_4` веса до `9.80` (`I=5`), **выход до ReLU до `-46.64`** (после ReLU `[0, 5.27]`) — именно он ломал `I <= 6` (`quant_max_gamma = 32.45` на `<18,6>`); `dense_5` веса до `8.21` (`I=5`), выход `[-1.04, 13.99]` (`I=5`).

### Подбор единой разрядности (`RF = 16`, `Strategy = Resource`, C-sim)

| Формат (`reuse`) | `quant_mae_price` | `total_mae_price` | `quant_mae_delta` | `total_mae_delta` | `quant_mae_gamma` | Комментарий |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`per_layer` (`4/8/8`)** | **`0.000013`** | **`0.001014`** | **`0.000045`** | **`0.006457`** | **`0.000239`** | **200 МГц, `170 нс`, `80%` DSP** |
| **`per_layer` (`4/16/16`)** | **`0.000013`** | **`0.001014`** | **`0.000045`** | **`0.006457`** | **`0.000239`** | **200 МГц, `205 нс`, `47.3%` DSP** |
| `<24,7>` (`16`) | `0.000076` | `0.001014` | `0.000076` | `0.006460` | `0.000133` | Почти без потерь, но `125 МГц` и `71.4%` DSP |
| `<22,7>` (`16`) | `0.000246` | `0.001030` | `0.000285` | `0.006469` | `0.000562` | Проигрыш к `float32` `+0.000016` |
| `<20,7>` (`16`) | `0.000843` | `0.001239` | `0.001099` | `0.006558` | `0.002517` | Заметная потеря по цене |
| `<18,7>` (`16`) | `0.003983` | `0.003937` | `0.004498` | `0.007713` | `0.008061` | Мало дробных бит (11 бит) |
| `<18,6>` (`16`) | `0.007365` | `0.007405` | `0.020107` | `0.024263` | `1.693717` | Переполнение при `I = 6` (`max_gamma = 32.45`) |
| `<16,6>` .. `<8,3>` (`16`) | `0.0113` .. `0.2677` | `0.0113` .. `0.2677` | `0.0284` .. `0.3743` | `0.0299` .. `0.3745` | `1.70` .. `3.97` | Сильное переполнение / нехватка бит |

### Сравнение `<24,7>` vs `RF16` vs `RF8` после Vivado OOC (`xc7z020clg400-1`)

| Метрика | `<24,7>` (`RF=16`, база) | `per_layer` (`RF=4/16/16`) | `per_layer` (`RF=4/8/8`) |
| :--- | :---: | :---: | :---: |
| `quant_mae_price` / `quant_max_price` | `0.000076` / `0.000122` | **`0.000013` / `0.000037`** | **`0.000013` / `0.000037`** |
| Vitis HLS Est. Clock | `10.516 нс` (`95.1 МГц`) | `5.356 нс` (`186.7 МГц`) | `5.356 нс` (`186.7 МГц`) |
| Vivado целевая частота | `125 МГц` (`8.000 нс`) | **`200 МГц` (`5.000 нс`)** | **`200 МГц` (`5.000 нс`)** |
| Vivado Setup `WNS` / `TNS` | `+0.076` / `0.000 нс` | **`+0.118` / `0.000 нс`** | **`+0.082` / `0.000 нс`** |
| Vivado Hold `WHS` / `WPWS` | `+0.058` / `+3.020 нс` | `+0.058` / `+1.520 нс` | `+0.058` / `+1.520 нс` |
| **DSP48E1** (из `220`) | `157` (`71.36%`) | **`104` (`47.27%`)** | `176` (`80.00%`) |
| **LUT** (из `53 200`) | `8 999` (`16.92%`) | **`7 947` (`14.94%`)** | `9 863` (`18.54%`) |
| **FF** (из `106 400`) | `17 781` (`16.71%`) | **`16 175` (`15.20%`)** | `20 363` (`19.14%`) |
| **BRAM_36K** (из `140`) | `21` (`15.00%`) | `21` (`15.00%`) | **`7` (`5.00%`)** |
| **On-Chip Power** | — | **`0.792 W` (`34.1 °C`)** | `1.079 W` (`37.4 °C`) |
| **Latency** | `41` такт = `328 нс` | `40–41` такт = `205 нс` | **`33–34` такта = `170 нс`** |
| **II** / пропускная способность | `29` = `232 нс` (`~4.31 млн/с`) | `28–29` = `145 нс` (`~6.90 млн/с`) | **`21–22` = `110 нс` (`~9.09 млн/с`)** |

*Примечание:* для этого предварительного прогона в `fpga/reports/relu32x32_rf8/` и `relu32x32_rf16/` сохранены `myproject_csynth.rpt` и отчёты Vivado OOC, но без `myproject_cosim.rpt` (полный комплект артефактов `cosim` + `SHA-256` собран на этапе 2 ниже).

---

## 4. Этап 2 (обновлённые модели `relu32x32_new` и `relu64x64`, 19–20.12.2026)

Из обновлённого комплекта моделей `american_put_models` выбраны и полностью проверены две лучшие архитектуры, проходящие оба порога точности (`MAE(price) <= 0.001`, `MAE(delta) <= 0.010`):

* **`relu32x32_new`** (`1 348` параметров, `4 → 32 → 32 → 4`, конфиг [model/per_layer_relu32x32_new.yaml](model/per_layer_relu32x32_new.yaml), таблица [fpga/quant_table_new.csv](fpga/quant_table_new.csv));
* **`relu64x64`** (`4 740` параметров, `4 → 64 → 64 → 4`, конфиг [model/per_layer_relu64x64.yaml](model/per_layer_relu64x64.yaml), таблица [fpga/quant_table_64x64.csv](fpga/quant_table_64x64.csv)).

### 4.1. Профилирование и подбор квантизации `relu64x64` (`RF = 32`, `1 000` точек)

Профилирование слоёв `relu64x64`:
* `input_layer_6`: `[0.000, 2.000]` → `ap_fixed<18,3>`.
* `dense_19` (`4 → 64`): веса `[-26.19, 11.37]` (`<24,6>`), смещения `[-7.46, 4.60]` (`<24,5>`), выход до ReLU на углах до `-3.79` (`<19,4>`), после ReLU `[0, 3.58]` (`<18,3>`). Фиксирован `ReuseFactor = 4`.
* `dense_20` (`64 → 64`): веса `[-9.86, 2.89]` (`<24,5>`), **выход до ReLU до `-46.83` на 50k датасете (`-48.71` в углу куба)** → обязательно `ap_fixed<22,7>`; после ReLU `[0, 5.47]` → `<18,4>`.
* `dense_21` (`64 → 4`): веса `[-5.48, 8.25]` (`<24,5>`), выход `gamma` до `13.90` (`<24,5>`).

| Формат | `overflow_ok` | `quant_mae_price` | `total_mae_price` *(≤ 0.001)* | `total_mae_delta` *(≤ 0.010)* | Комментарий |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`per_layer` (`24×18`)** | **`True`** | **`0.000024`** | **`0.000766`** ✓ | **`0.005461`** ✓ | Δ к `float32`: `+0.000001` |
| `<24,7>` | `True` | `0.000101` | `0.000774` ✓ | `0.005466` ✓ | Единая сетка `24×24` |
| `<20,7>` | `True` | `0.001314` | `0.001449` ✗ | `0.005723` ✓ | Мало дробных бит |
| `<18,7>` | `True` | `0.006482` | `0.006501` ✗ | `0.008481` ✓ | Мало дробных бит |
| `<16,6>` | **`False`** | `0.014223` | `0.014247` ✗ | `0.035822` ✗ | Переполнение `dense_20` до ReLU |

### 4.2. Полная точность: `float32` vs квантизация vs итог (`1 000` точек `us_put_testdataset.csv`)

| Модель / выход | `float32` `MAE / RMSE / Max` | `quant` `MAE / Max` *(ПЛИС − Keras)* | `total` `MAE / RMSE / Max` *(ПЛИС − CSV)* |
| :--- | :---: | :---: | :---: |
| **`relu32x32_new` — `price`** | `0.000899 / 0.001211 / 0.007883` | **`0.000013 / 0.000039`** | `0.000899 / 0.001210 / 0.007855` ✓ |
| **`relu32x32_new` — `delta`** | `0.006242 / 0.009151 / 0.079554` | **`0.000044 / 0.000252`** | `0.006240 / 0.009148 / 0.079443` ✓ |
| **`relu32x32_new` — `gamma`** | `0.065071 / 0.180536 / 3.229521` | **`0.000236 / 0.014046`** | `0.065041 / 0.180496 / 3.230535` |
| **`relu32x32_new` — `vega`** | `0.005029 / 0.007524 / 0.073893` | **`0.000018 / 0.000175`** | `0.005028 / 0.007521 / 0.073852` |
| **`relu64x64` — `price`** | `0.000765 / 0.001014 / 0.008158` | `0.000024 / 0.000056` | **`0.000766 / 0.001014 / 0.008122`** ✓ |
| **`relu64x64` — `delta`** | `0.005460 / 0.007917 / 0.073097` | `0.000055 / 0.000284` | **`0.005461 / 0.007917 / 0.073057`** ✓ |
| **`relu64x64` — `gamma`** | `0.061786 / 0.164612 / 2.687835` | `0.000248 / 0.015010` | **`0.061773 / 0.164631 / 2.689950`** |
| **`relu64x64` — `vega`** | `0.004553 / 0.006743 / 0.069974` | `0.000018 / 0.000177` | **`0.004553 / 0.006741 / 0.069908`** |

*Примечание по `near_boundary` и `50 000` точкам:*
* На подвыборке `near_boundary == 1` (`70` из `1 000` точек) сосредоточены **все максимальные ошибки по грекам** (`delta`, `gamma`, `vega`): у `relu32x32_new` (`MAE / Max`): `price 0.000504 / 0.003166`, `delta 0.009590 / 0.079443`, `gamma 0.320480 / 3.230535`, `vega 0.010227 / 0.073852`; у `relu64x64`: `price 0.000707 / 0.002408`, `delta 0.010432 / 0.073057`, `gamma 0.313819 / 2.689950`, `vega 0.010251 / 0.069908`. При этом вклад квантизации — доли процента (`quant_max_price <= 0.000056`, `quant_max_delta <= 0.000284`).
* Дополнительная проверка `relu32x32_new` в C-sim на **всех `50 000` точках** датасета подтвердила стабильность квантизации без выбросов и переполнений: `quant MAE / Max` = `price 0.000013 / 0.000048`, `delta 0.000044 / 0.000377`, `gamma 0.000227 / 0.043581`, `vega 0.000018 / 0.000412`.

### 4.3. Итоговые характеристики после Place & Route (`xc7z020clg400-1`, `200 МГц` / `5.000 нс`)

Все три финальных кандидата **полностью закрывают `200 МГц`** (`WNS > 0`, `TNS = 0`, `WHS > 0`) и проходят побайтовую сверку C/RTL co-simulation:

| Метрика | `relu32x32_new_rf8` (`RF=4/8/8`) | `relu64x64_rf32_opt` (`RF=4/32/32`) | `relu64x64_rf64_clk4` (`RF=4/64/64`, HLS `4.0 нс`) |
| :--- | :---: | :---: | :---: |
| C/RTL Co-simulation (`xsim`, `SHA-256`) | **`Verilog \| Pass`** ✓ | **`Verilog \| Pass`** ✓ | **`Verilog \| Pass`** ✓ |
| Vitis HLS Est. Clock | `5.356 нс` | `4.231 нс` | `4.231 нс` *(цель `4.0 нс`)* |
| Vivado Setup `WNS` / `TNS` (`200 МГц`) | **`+0.118 нс`** / `0.000` (`0/43 967`) | **`+0.099 нс`** / `0.000` (`0/71 911`) | **`+0.004 нс`** / `0.000` (`0/61 694`) |
| Vivado Hold `WHS` / `WPWS` | `+0.096` / `+1.520 нс` | `+0.098` / `+1.520 нс` | `+0.096` / `+1.520 нс` |
| **DSP48E1** (из `220`) | `176` (`80.00%`) | `200` (`90.91%`) | **`132` (`60.00%`)** |
| **BRAM_36K** (из `140`) | **`7.5` (`5.36%`)** | `35` (`25.00%`) | `20` (`14.29%`) |
| **Slice LUT** (из `53 200`) | **`9 863` (`18.54%`)** | `15 792` (`29.68%`) | `13 442` (`25.27%`) |
| **Slice FF** (из `106 400`) | **`20 320` (`19.10%`)** | `32 026` (`30.10%`) | `27 374` (`25.73%`) |
| **On-Chip Power** (`T_j`) | **`1.080 W`** (`37.5 °C`) | `1.734 W` (`45.0 °C`) | `1.255 W` (`39.5 °C`) |
| **Latency** (`5.0 нс`/такт) | **`33–34` такта = `170 нс`** | `56–57` тактов = `285 нс` | `88–89` тактов = `445 нс` |
| **Initiation Interval (II)** | **`21–22` такта** (`110 нс`) | `44–45` тактов (`225 нс`) | `76–77` тактов (`385 нс`) |
| **Пиковая пропускная способность** | **`~9.09 млн/с`** | `~4.44 млн/с` | `~2.60 млн/с` |

### 4.4. История закрытия таймингов для `relu64x64` (почему появились `_opt` и `_clk4`)

| Прогон | Настройка Vivado / HLS | `WNS` | `TNS` (failing) | DSP | BRAM | Power | Итог |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `relu64x64_rf32` | `vivado_ooc.tcl` (default) | `−0.358 нс` | `−54.538 нс` (`368`) | `200` | `35` | `1.796 W` | High-fanout сброс/установка в `dense_19` (`fo = 1515 → 1664`) |
| **`relu64x64_rf32_opt`** | `vivado_ooc_opt.tcl` (`fanout_limit 100`) | **`+0.099 нс`** | **`0.000`** (`0`) | `200` | `35` | **`1.734 W`** | **Closed 200 МГц** |
| `relu64x64_rf64` | `vivado_ooc_opt.tcl` (`HLS 5.0 нс`) | `−0.279 нс` | `−4.131 нс` (`45`) | `132` | `20` | `1.054 W` | 64-входовый mux в `dense_20` (`ir_reg_1109_reg[0]`, `fo = 598`) |
| `relu64x64_rf64_opt` | `vivado_ooc_fanout_opt.tcl` (`MAX_FANOUT 32`) | `−0.031 нс` | `−0.069 нс` (`4`) | `132` | `20` | `1.040 W` | `Fmax ≈ 198.8 МГц` (дефицит снижен в 9×) |
| **`relu64x64_rf64_clk4`** | `HLS --clock-ns 4.0` + `vivado_ooc.tcl` (`5.0 нс`) | **`+0.004 нс`** | **`0.000`** (`0`) | **`132`** | **`20`** | **`1.255 W`** | **Closed 200 МГц**, `+1` такт задержки (`445 нс`) |

### Выводы для выбора конфигурации (в итоговый отчёт)

* **`relu32x32_new_rf8`** — лучший баланс скорости (`170 нс`, `~9.09 млн/с`, в **5.9×** быстрее бюджета `1 мкс`), памяти (`7.5` BRAM), логики (`~19%`) и энергопотребления (`1.080 W`) при обоих пройденных порогах точности.
* **`relu64x64_rf32_opt`** — максимальная точность на всех 4 выходах (`price MAE = 0.000766`, −15% к `32×32`) при `285 нс` (`~4.44 млн/с`), но занимает `91%` DSP (`200/220`) и потребляет `1.734 W`.
* **`relu64x64_rf64_clk4`** — **та же максимальная точность**, но освобождает **`40%` DSP** (`132/220`), использует меньше BRAM (`20` против `35`) и потребляет `1.255 W` при задержке `445 нс` (в **2.25×** быстрее бюджета `1 мкс`).

---

## 5. Этап 3 (модели `max_errors_models` на доисправленном датасете, 20.12.2026)

Обе модели из `us_put/max_errors_models/` (`relu32x32.keras`, `1 348` параметров; `relu64x64.keras`, `4 740` параметров; отчёт `max_error_report.pdf`) обучены на **доисправленном обучающем датасете** с дополнительными штрафами `Max Error` + `L4` и проверены на **новом исправленном тестовом датасете** `us_put/test_dataset/american_put_dataset.csv` (`1 000` точек, `70` точек `near_boundary == 1`, столбцы `S,T,r,sigma,put_price,delta,gamma,vega,near_boundary`).

Конфиги послойной квантизации `24×18`:
* **`relu32x32`** (`input_layer_18`, `dense_54..56`) — [model/per_layer_relu32x32_maxerr.yaml](model/per_layer_relu32x32_maxerr.yaml) (`dense_54` с `ReuseFactor: 4`, `dense_54.result` `<19,4>`, `dense_55.result` `<22,7>`).
* **`relu64x64`** (`input_layer_17`, `dense_51..53`) — [model/per_layer_relu64x64_maxerr.yaml](model/per_layer_relu64x64_maxerr.yaml) (`dense_51` с `ReuseFactor: 4`, `dense_51.result` `<19,4>`, `dense_52.result` `<22,7>`).
* Проверка диапазонов на `50 000` точках `us_put/american_put_dataset.csv` + `16` углах куба входов подтвердила отсутствие переполнений на всех слоях (`overflow_ok = True`). Сводная таблица HLS + C-sim + cosim: [fpga/quant_table_maxerr.csv](fpga/quant_table_maxerr.csv).

### 5.1. Полная точность на новом тестовом датасете (`1 000` точек)

*(У `relu64x64_maxerr_rf32` и `relu64x64_maxerr_rf64_clk4` предсказания побитово идентичны: общий `SHA-256` `da7176b60327...`.)*

| Модель / выход | `float32` `MAE / RMSE / Max` | `quant` `MAE / Max` *(ПЛИС − Keras)* | `total` `MAE / RMSE / Max` *(ПЛИС − CSV)* |
| :--- | :---: | :---: | :---: |
| **`relu32x32` — `price`** *(≤ 0.001)* | `0.000839 / 0.001102 / 0.004381` | **`0.000016 / 0.000042`** | **`0.000840 / 0.001103 / 0.004357`** ✓ |
| **`relu32x32` — `delta`** *(≤ 0.010)* | `0.006360 / 0.008653 / 0.047609` | **`0.000051 / 0.000263`** | **`0.006361 / 0.008651 / 0.047556`** ✓ |
| **`relu32x32` — `gamma`** | `0.079431 / 0.328569 / 6.218185` | `0.000250 / 0.014351` | `0.079454 / 0.328854 / 6.224292` |
| **`relu32x32` — `vega`** | `0.005388 / 0.007686 / 0.042949` | `0.000014 / 0.000211` | `0.005387 / 0.007683 / 0.042920` |
| **`relu64x64` — `price`** *(≤ 0.001)* | `0.000714 / 0.000937 / 0.004444` | `0.000024 / 0.000054` | **`0.000715 / 0.000937 / 0.004405`** ✓ |
| **`relu64x64` — `delta`** *(≤ 0.010)* | `0.005648 / 0.007609 / 0.040455` | `0.000060 / 0.000277` | **`0.005647 / 0.007608 / 0.040396`** ✓ |
| **`relu64x64` — `gamma`** | `0.069771 / 0.221197 / 3.540135` | `0.000239 / 0.010324` | `0.069806 / 0.221378 / 3.548074` |
| **`relu64x64` — `vega`** | `0.004713 / 0.007019 / 0.066063` | `0.000017 / 0.000184` | `0.004712 / 0.007016 / 0.066034` |

Для сравнения с единой разрядностью `<24,7>` (C-sim из [fpga/quant_table_maxerr.csv](fpga/quant_table_maxerr.csv)):
* `relu32x32` `<24,7>`: `quant_mae_price = 0.000069` (vs `0.000016` в `per_layer`), `total_mae_price = 0.000846`, `total_mae_delta = 0.006366`;
* `relu64x64` `<24,7>`: `quant_mae_price = 0.000095` (vs `0.000024` в `per_layer`), `total_mae_price = 0.000718`, `total_mae_delta = 0.005651`.

На подвыборке `near_boundary == 1` (`70` точек) остаются максимумы ошибок по грекам:
* **`relu32x32`:** `price MAE = 0.000648 (max 0.004194)`, `delta MAE = 0.010241 (max 0.047556)`, `gamma MAE = 0.478408 (max 6.224292)`, `vega MAE = 0.011294 (max 0.042920)`.
* **`relu64x64`:** `price MAE = 0.000695 (max 0.002198)`, `delta MAE = 0.009352 (max 0.040396)`, `gamma MAE = 0.379611 (max 3.548074)`, `vega MAE = 0.010804 (max 0.066034)`.

### 5.2. Итоговые характеристики после Place & Route (`xc7z020clg400-1`, `200 МГц` / `5.000 нс`)

| Метрика | `relu32x32_maxerr_rf8` (`RF=4/8/8`) | `relu64x64_maxerr_rf32_opt` (`RF=4/32/32`) | `relu64x64_maxerr_rf64_clk4` (`RF=4/64/64`, HLS `4.0 нс`) |
| :--- | :---: | :---: | :---: |
| C/RTL Co-simulation (`xsim`, `SHA-256`) | **`Verilog \| Pass`** ✓ (`b9db5a76b0fa...`) | **`Verilog \| Pass`** ✓ (`da7176b60327...`) | **`Verilog \| Pass`** ✓ (`da7176b60327...`) |
| Vitis HLS Est. Clock | `5.356 нс` | `4.231 нс` | `4.231 нс` *(цель `4.0 нс`)* |
| Vivado Setup `WNS` / `TNS` (`200 МГц`) | **`+0.052 нс`** / **`0.000`** (`0/44 762`) ✓ | **`+0.066 нс`** / **`0.000`** (`0/72 312`) ✓ | `−0.049 нс` / `−0.129` (`3/61 658`, `Fmax ≈ 198.1 МГц`)* |
| Vivado Hold `WHS` / `WPWS` | `+0.098` / `+1.520 нс` | `+0.096` / `+1.520 нс` | `+0.058` / `+1.520 нс` |
| **DSP48E1** (из `220`) | `176` (`80.00%`) | `200` (`90.91%`) | **`132` (`60.00%`)** |
| **BRAM Tile** (из `140`) | **`7`** (`5.00%`: `6×36K + 2×18K`) | `35` (`25.00%`: `34×36K + 2×18K`) | `20` (`14.29%`: `19×36K + 2×18K`) |
| **Slice LUT** (из `53 200`) | **`10 009` (`18.81%`)** | `15 813` (`29.72%`) | `13 436`–`13 439` (`25.26%`) |
| **Slice FF** (из `106 400`) | **`20 640` (`19.40%`)** | `32 359` (`30.41%`) | `27 338` (`25.69%`) |
| **On-Chip Power** (`T_j`) | **`1.095 W`** (`37.6 °C`) | `1.760 W` (`45.3 °C`) | `1.219 W` (`39.1 °C`) |
| **Latency** (`5.0 нс`/такт) | **`33–34` такта = `170 нс`** | `56–57` тактов = `285 нс` | `88–89` тактов = `445 нс` |
| **Initiation Interval (II)** | **`21–22` такта** (`110 нс`) | `44–45` тактов (`225 нс`) | `76–77` тактов (`385 нс`) |
| **Пиковая пропускная способность** | **`~9.09 млн/с`** | `~4.44 млн/с` | `~2.60 млн/с` |

*\*Примечание по `relu64x64_maxerr_rf64_clk4`:* с базовым `vivado_ooc.tcl` было `WNS = −0.203 нс` (`8` failing, `TNS = −0.626 нс`, `1.218 W`); после прогона `vivado_ooc_fanout_opt.tcl` с `__none__` дефицит сократился в 4× до `WNS = −0.049 нс` (`3` failing: `config6` `data_35_val50_phi_reg_2119_reg[14]` → `a_reg_3067_reg[14]` и два пути с `config4` `ir_reg_1107_pp0_iter1_reg_reg[0]` `fo=128`). При необходимости закрыть `200 МГц` с запасом достаточно запустить `vivado_ooc_fanout_opt.tcl` с `max_fanout=16` и паттерном `"*ir_reg_*_reg*"` — пересборку HLS выполнять не нужно.

*Важное наблюдение по запуску:* при одновременном запуске нескольких `make_ip.py` с `--append` в один `--table` возможна гонка записи CSV — для каждого параллельного прогона лучше задавать отдельный файл таблицы.

---

## 6. Этап 4 (финальные дообученные модели `american_put_final`, 20.12.2026)

Обе модели из `us_put/american_put_final/` (`relu32x32.keras`, `1 348` параметров; `relu64x64.keras`, `4 740` параметров; отчёт `finetuning_report.pdf`) прошли двухэтапное дообучение на объединённом датасете из **`100 000` примеров** (`50k` исходных + `50k` новых; по `35k` train / `7.5k` val / `7.5k` test из каждого набора) со штрафами `Max Error` + `L4`. Проверка на ПЛИС выполнена на обновлённом тестовом файле `us_put/test_dataset/american_put_dataset.csv` (`1 000` точек, столбцы `S,T,r,sigma,put_price,delta,gamma,vega`, без `near_boundary`).

Имена слоёв полностью совпали с Этапом 3, поэтому переиспользованы существующие конфиги послойной квантизации `24×18`:
* **`relu32x32`** (`input_layer_18`, `dense_54..56`) — [model/per_layer_relu32x32_maxerr.yaml](model/per_layer_relu32x32_maxerr.yaml) (`dense_54` с `ReuseFactor: 4`, `dense_54.result` `<19,4>`, `dense_55.result` `<22,7>`).
* **`relu64x64`** (`input_layer_17`, `dense_51..53`) — [model/per_layer_relu64x64_maxerr.yaml](model/per_layer_relu64x64_maxerr.yaml) (`dense_51` с `ReuseFactor: 4`, `dense_51.result` `<19,4>`, `dense_52.result` `<22,7>`).
* **Стресс-проверка диапазонов:** на **`250 081` точке** (`50k` из датасета + `200k` случайных по всему кубу `[0.7, 1.3] × [0.05, 2.0] × [0.1, 0.6] × [0.0, 0.1]` + сетка `3⁴ = 81`) и по точной аналитической границе первого слоя переполнений нет (`overflow_ok = True`). Самые плотные места: выход ReLU первого слоя (`90%` от `<18,3>`: `3.582` / `3.590` vs `4.0`), `dense_54.bias` (`87%` от `<24,4>`: `-6.973` vs `-8.0`) и выходной слой (`83%` / `80%` от `<24,5>`). Второй скрытый слой до ReLU уходит до `-48.28` / `-48.30` (`75%` от `<22,7>`).
* Сводная таблица HLS + C-sim + cosim: [fpga/quant_table_final.csv](fpga/quant_table_final.csv) (и раздельные таблицы `quant_table_final_32_rf8.csv`, `quant_table_final_64_rf32.csv`, `quant_table_final_64_rf64.csv`).

### 6.1. Полная точность (`1 000` точек обновлённого тестового датасета)

*(У `relu64x64_final_rf32` и `relu64x64_final_rf64_clk4` предсказания побитово идентичны: общий `SHA-256` `ede0358b30119ae5...`.)*

| Модель / выход | `float32` `MAE / RMSE / Max` | `quant` `MAE / Max` *(ПЛИС − Keras)* | `total` `MAE / RMSE / Max` *(ПЛИС − CSV)* |
| :--- | :---: | :---: | :---: |
| **`relu32x32` — `price`** *(≤ 0.001)* | `0.000784 / 0.001020 / 0.003647` | **`0.000016 / 0.000039`** | **`0.000784 / 0.001021 / 0.003651`** ✓ |
| **`relu32x32` — `delta`** *(≤ 0.010)* | `0.006242 / 0.008294 / 0.046376` | **`0.000046 / 0.000266`** | **`0.006241 / 0.008289 / 0.046349`** ✓ |
| **`relu32x32` — `gamma`** | `0.089962 / 0.380932 / 7.460735` | `0.000229 / 0.008806` | `0.089967 / 0.381097 / 7.466435` |
| **`relu32x32` — `vega`** | `0.005321 / 0.007798 / 0.044315` | `0.000015 / 0.000159` | `0.005319 / 0.007796 / 0.044281` |
| **`relu64x64` — `price`** *(≤ 0.001)* | `0.000567 / 0.000732 / 0.002877` | `0.000031 / 0.000061` | **`0.000569 / 0.000733 / 0.002847`** ✓ |
| **`relu64x64` — `delta`** *(≤ 0.010)* | `0.004916 / 0.006601 / 0.039221` | `0.000056 / 0.000237` | **`0.004912 / 0.006594 / 0.039178`** ✓ |
| **`relu64x64` — `gamma`** | `0.075598 / 0.257607 / 3.982894` | `0.000249 / 0.013445` | `0.075609 / 0.257697 / 3.988881` |
| **`relu64x64` — `vega`** | `0.004265 / 0.006525 / 0.048129` | `0.000022 / 0.000187` | `0.004264 / 0.006522 / 0.048119` |

*(По сравнению с Этапом 3 `max_errors_models` заметно улучшились ключевые метрики на тесте: у `64×64` `total MAE(price)` снизился с `0.000715` до **`0.000569`**, `MAE(delta)` — с `0.005647` до **`0.004912`**, `max(price)` — с `0.004405` до **`0.002847`**.)*

### 6.2. Итоговые характеристики после Place & Route (`xc7z020clg400-1`, `200 МГц` / `5.000 нс`)

Все три финальные конфигурации **полностью закрывают `200 МГц`** (`WNS > 0`, `TNS = 0`, `THS = 0`, `WPWS > 0`) и проходят побайтовую сверку C/RTL co-simulation:

| Метрика | `relu32x32_final_rf8` (`RF=4/8/8`) | `relu64x64_final_rf32_opt` (`RF=4/32/32`) | `relu64x64_final_rf64_clk4` (`RF=4/64/64`, HLS `4.0 нс`) |
| :--- | :---: | :---: | :---: |
| C/RTL Co-simulation (`xsim`, `SHA-256`) | **`Verilog \| Pass`** ✓ (`3131ec987ebcdd85...`) | **`Verilog \| Pass`** ✓ (`ede0358b30119ae5...`) | **`Verilog \| Pass`** ✓ (`ede0358b30119ae5...`) |
| Vitis HLS Est. Clock | `5.356 нс` | `4.231 нс` | `4.231 нс` *(цель `4.0 нс`)* |
| Vivado Setup `WNS` / `TNS` (`200 МГц`) | **`+0.112 нс` / `0.000`** (`0/44 843`) ✓ | **`+0.019 нс` / `0.000`** (`0/72 073`) ✓ | **`+0.009 нс` / `0.000`** (`0/62 174`) ✓ |
| Vivado Hold `WHS` / `WPWS` | `+0.098` / `+1.520 нс` | `+0.098` / `+1.520 нс` | `+0.098` / `+1.520 нс` |
| **DSP48E1** (из `220`) | `176` (`80.00%`) | `200` (`90.91%`) | **`132` (`60.00%`)** |
| **BRAM Tile** (из `140`) | **`7`** (`5.00%`: `6×36K + 2×18K`) | `35.5` (`25.36%`: `35×36K + 1×18K`) | `20` (`14.29%`: `19×36K + 2×18K`) |
| **Slice LUT** (из `53 200`) | **`10 010` (`18.82%`)** | `15 724` (`29.56%`) | `13 450` (`25.28%`) |
| **Slice FF** (из `106 400`) | **`20 691` (`19.45%`)** | `32 125` (`30.19%`) | `27 543` (`25.89%`) |
| **On-Chip Power** (`T_j`) | **`1.103 W`** (`37.7 °C`) | `1.759 W` (`45.3 °C`) | `1.263 W` (`39.6 °C`) |
| **Dynamic / Static Power** | `0.983` / `0.120 W` | `1.620` / `0.139 W` | `1.139` / `0.125 W` |
| **Latency** (`5.0 нс`/такт) | **`33–34` такта = `170 нс`** | `56–57` тактов = `285 нс` | `88–89` тактов = `445 нс`* |
| **Initiation Interval (II)** | **`21–22` такта** (`110 нс`) | `44–45` тактов (`225 нс`) | `76–77` тактов (`385 нс`) |
| **Пиковая пропускная способность** | **`~9.09 млн/с`** | `~4.44 млн/с` | `~2.60 млн/с` |

*\*В столбце `latency_ns` файла `quant_table_final.csv` для `relu64x64_final_rf64_clk4` записано `356.0 нс` (от HLS-периода `4.0 нс`); на реальной рабочей частоте `200 МГц` (`5.0 нс`) задержка составляет `89 × 5.0 = 445 нс`, `II = 77 × 5.0 = 385 нс`.*

*Примечание по закрытию таймингов:* для `relu64x64_final_rf64_clk4` сработала более агрессивная прицельная репликация в `vivado_ooc_fanout_opt.tcl` (`max_fanout = 16`, паттерн `"*ir_reg_*_reg*"`), что позволило закрыть `200 МГц` (`WNS = +0.009 нс`, `TNS = 0.000`).

### Выводы для финального выбора конфигурации

* **`relu32x32_final_rf8`** — максимальная скорость (`170 нс`, `~9.09 млн/с`, в **5.9×** быстрее бюджета `1 мкс`), минимальный расход памяти (`7` BRAM), логики (`~19%`) и энергии (`1.103 W`).
* **`relu64x64_final_rf32_opt`** — максимальная точность (`price MAE = 0.000569`, `delta MAE = 0.004912`) при `285 нс` (`~4.44 млн/с`), но занимает `90.9%` DSP (`200/220`) и потребляет `1.759 W`.
* **`relu64x64_final_rf64_clk4`** — **та же максимальная точность и закрытые `200 МГц`**, при этом освобождает `40%` DSP (`132/220`), использует `20` BRAM и потребляет `1.263 W` при задержке `445 нс` (в **2.25×** быстрее бюджета `1 мкс`).

---

## 7. Структура файлов и артефактов

### В репозитории (ветка `FPGA`)

* `us_put/README.md` — этот документ (общая сводка и воспроизведение).
* `us_put/fpga/REPORT.md` — готовый текст раздела итогового отчёта по аппаратной реализации.
* `us_put/fpga/quant_table.csv` — сетка квантизации для предварительной `relu32x32`.
* `us_put/fpga/quant_table_new.csv` — замеры `relu32x32_new_rf8` (`MAE`, `RMSE`, `Max`, `overflow_ok`, `cosim`).
* `us_put/fpga/quant_table_64x64.csv` — сетка и синтез для `relu64x64` (`RF=32`, `RF=64`, `clk4`).
* `us_put/fpga/quant_table_maxerr.csv` — замеры Этапа 3 (`max_errors_models`: `<24,7>` и `per_layer` для `RF=8/32/64`).
* `us_put/fpga/quant_table_final.csv` — итоговая таблица Этапа 4 (`american_put_final`: `RF=8/32/64`).
* `us_put/fpga/timing.xdc` — ограничение `create_clock -period 5.000 [get_ports ap_clk]`.
* `us_put/fpga/vivado_ooc.tcl`, `vivado_ooc_opt.tcl`, `vivado_ooc_fanout_opt.tcl` — скрипты Vivado OOC.
* `us_put/fpga/reports/` — сохранённые исходные отчёты Vitis HLS, `xsim` (`csim_results.log`, `rtl_cosim_results.log`, `myproject_cosim.rpt`), `hls4ml_config.yml` и Vivado (`timing_summary_routed.rpt`, `utilization_placed.rpt`, `power_routed.rpt`); см. [fpga/reports/README.md](fpga/reports/README.md).
* `us_put/model/per_layer.yaml`, `per_layer_relu32x32_new.yaml`, `per_layer_relu64x64.yaml`, `per_layer_relu32x32_maxerr.yaml`, `per_layer_relu64x64_maxerr.yaml` — конфиги послойной разрядности.

### Локальные файлы (исключены через `.gitignore`)

* `us_put/american_put_models/` — архив обученных моделей Keras и ноутбуков (хранятся отдельно у Феди / на Drive).
* `us_put/max_errors_models/` — дообученные модели Этапа 3 (`relu32x32.keras`, `relu64x64.keras`, `max_error_report.pdf`).
* `us_put/american_put_final/` — финальные дообученные модели Этапа 4 (`relu32x32.keras`, `relu64x64.keras`, `finetuning_report.pdf`).
* `us_put/fpga/quant_table_final_*.csv` — раздельные промежуточные таблицы параллельных запусков Этапа 4 (объединены в `quant_table_final.csv`).
* `us_put/test_dataset/us_put_testdataset.csv`, `us_put/test_dataset/american_put_dataset.csv` — тестовые выборки по `1 000` точек.
* `hls/` — сгенерированные проекты Vitis HLS, IP-блоки (`impl/ip`) и выгрузки `hls_predictions.csv` для сквозной проверки.

---

## 8. Как воспроизвести текущие сборки

### `relu32x32_new_rf8` (`200 МГц`, `WNS = +0.118 нс`)

```bash
python make_ip.py --model us_put/american_put_models/model/best_by_architecture/relu32x32.keras --points us_put/test_dataset/us_put_testdataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu32x32_new.yaml --reuse 8 --strategy Resource --clock-ns 5.0 --out hls/relu32x32_new_rf8 --table us_put/fpga/quant_table_new.csv --append --no-profile --synth --cosim --export --pred-out hls/relu32x32_new_rf8/hls_predictions.csv --save-reports us_put/fpga/reports/relu32x32_new_rf8
vivado -mode batch -source us_put/fpga/vivado_ooc.tcl -tclargs hls/relu32x32_new_rf8/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu32x32_new_rf8 5.000
```

### `relu64x64_rf32_opt` (`200 МГц`, `WNS = +0.099 нс`)

```bash
python make_ip.py --model us_put/american_put_models/model/best_by_architecture/relu64x64.keras --points us_put/test_dataset/us_put_testdataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu64x64.yaml --reuse 32 --strategy Resource --clock-ns 5.0 --out hls/relu64x64_rf32 --table us_put/fpga/quant_table_64x64.csv --append --no-profile --synth --cosim --export --pred-out hls/relu64x64_rf32/prj_per_layer/hls_predictions.csv --save-reports us_put/fpga/reports/relu64x64_rf32
vivado -mode batch -source us_put/fpga/vivado_ooc_opt.tcl -tclargs hls/relu64x64_rf32/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu64x64_rf32_opt 5.000 100
```

### `relu64x64_rf64_clk4` (`200 МГц`, `WNS = +0.004 нс`, `132` DSP)

```bash
python make_ip.py --model us_put/american_put_models/model/best_by_architecture/relu64x64.keras --points us_put/test_dataset/us_put_testdataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu64x64.yaml --reuse 64 --strategy Resource --clock-ns 4.0 --out hls/relu64x64_rf64_clk4 --table us_put/fpga/quant_table_64x64.csv --append --no-profile --synth --cosim --export --pred-out hls/relu64x64_rf64_clk4/prj_per_layer/hls_predictions.csv --save-reports us_put/fpga/reports/relu64x64_rf64_clk4
vivado -mode batch -source us_put/fpga/vivado_ooc.tcl -tclargs hls/relu64x64_rf64_clk4/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu64x64_rf64_clk4 5.000
```

### `relu32x32_maxerr_rf8` (Этап 3, `200 МГц`, `WNS = +0.052 нс`)

```bash
python make_ip.py --model us_put/max_errors_models/relu32x32.keras --points us_put/test_dataset/american_put_dataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu32x32_maxerr.yaml --reuse 8 --strategy Resource --clock-ns 5.0 --out hls/relu32x32_maxerr_rf8 --table us_put/fpga/quant_table_maxerr.csv --append --no-profile --synth --cosim --export --pred-out hls/relu32x32_maxerr_rf8/hls_predictions.csv --save-reports us_put/fpga/reports/relu32x32_maxerr_rf8
"C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat" -mode batch -source us_put/fpga/vivado_ooc.tcl -tclargs hls/relu32x32_maxerr_rf8/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu32x32_maxerr_rf8 5.000
```

### `relu64x64_maxerr_rf32_opt` (Этап 3, `200 МГц`, `WNS = +0.066 нс`)

```bash
python make_ip.py --model us_put/max_errors_models/relu64x64.keras --points us_put/test_dataset/american_put_dataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu64x64_maxerr.yaml --reuse 32 --strategy Resource --clock-ns 5.0 --out hls/relu64x64_maxerr_rf32 --table us_put/fpga/quant_table_maxerr.csv --append --no-profile --synth --cosim --export --pred-out hls/relu64x64_maxerr_rf32/prj_per_layer/hls_predictions.csv --save-reports us_put/fpga/reports/relu64x64_maxerr_rf32
"C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat" -mode batch -source us_put/fpga/vivado_ooc_opt.tcl -tclargs hls/relu64x64_maxerr_rf32/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu64x64_maxerr_rf32_opt 5.000 100
```

### `relu64x64_maxerr_rf64_clk4` (Этап 3, `Fmax ≈ 198.1 МГц`, `132` DSP)

```bash
python make_ip.py --model us_put/max_errors_models/relu64x64.keras --points us_put/test_dataset/american_put_dataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu64x64_maxerr.yaml --reuse 64 --strategy Resource --clock-ns 4.0 --out hls/relu64x64_maxerr_rf64_clk4 --table us_put/fpga/quant_table_maxerr.csv --append --no-profile --synth --cosim --export --pred-out hls/relu64x64_maxerr_rf64_clk4/prj_per_layer/hls_predictions.csv --save-reports us_put/fpga/reports/relu64x64_maxerr_rf64_clk4
"C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat" -mode batch -source us_put/fpga/vivado_ooc_fanout_opt.tcl -tclargs hls/relu64x64_maxerr_rf64_clk4/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu64x64_maxerr_rf64_clk4 5.000 32 __none__
```

### `relu32x32_final_rf8` (Этап 4, `200 МГц`, `WNS = +0.112 нс`)

```cmd
mkdir "us_put\fpga\reports\relu32x32_final_rf8" 2>nul & python make_ip.py --model us_put/american_put_final/relu32x32.keras --points us_put/test_dataset/american_put_dataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu32x32_maxerr.yaml --reuse 8 --strategy Resource --clock-ns 5.0 --out hls/relu32x32_final_rf8 --table us_put/fpga/quant_table_final_32_rf8.csv --no-profile --synth --cosim --export --pred-out hls/relu32x32_final_rf8/hls_predictions.csv --save-reports us_put/fpga/reports/relu32x32_final_rf8 && "C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat" -mode batch -log us_put/fpga/reports/relu32x32_final_rf8/vivado.log -journal us_put/fpga/reports/relu32x32_final_rf8/vivado.jou -source us_put/fpga/vivado_ooc.tcl -tclargs hls/relu32x32_final_rf8/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu32x32_final_rf8 5.000
```

### `relu64x64_final_rf32_opt` (Этап 4, `200 МГц`, `WNS = +0.019 нс`)

```cmd
mkdir "us_put\fpga\reports\relu64x64_final_rf32_opt" 2>nul & python make_ip.py --model us_put/american_put_final/relu64x64.keras --points us_put/test_dataset/american_put_dataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu64x64_maxerr.yaml --reuse 32 --strategy Resource --clock-ns 5.0 --out hls/relu64x64_final_rf32 --table us_put/fpga/quant_table_final_64_rf32.csv --no-profile --synth --cosim --export --pred-out hls/relu64x64_final_rf32/hls_predictions.csv --save-reports us_put/fpga/reports/relu64x64_final_rf32 && "C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat" -mode batch -log us_put/fpga/reports/relu64x64_final_rf32_opt/vivado.log -journal us_put/fpga/reports/relu64x64_final_rf32_opt/vivado.jou -source us_put/fpga/vivado_ooc_opt.tcl -tclargs hls/relu64x64_final_rf32/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu64x64_final_rf32_opt 5.000 100
```

### `relu64x64_final_rf64_clk4` (Этап 4, `200 МГц`, `WNS = +0.009 нс`, `132` DSP)

```cmd
mkdir "us_put\fpga\reports\relu64x64_final_rf64_clk4" 2>nul & python make_ip.py --model us_put/american_put_final/relu64x64.keras --points us_put/test_dataset/american_put_dataset.csv --input-cols S,T,sigma,r --per-layer us_put/model/per_layer_relu64x64_maxerr.yaml --reuse 64 --strategy Resource --clock-ns 4.0 --out hls/relu64x64_final_rf64_clk4 --table us_put/fpga/quant_table_final_64_rf64.csv --no-profile --synth --cosim --export --pred-out hls/relu64x64_final_rf64_clk4/hls_predictions.csv --save-reports us_put/fpga/reports/relu64x64_final_rf64_clk4 && "C:\AMDDesignTools\2025.2\Vivado\bin\vivado.bat" -mode batch -log us_put/fpga/reports/relu64x64_final_rf64_clk4/vivado.log -journal us_put/fpga/reports/relu64x64_final_rf64_clk4/vivado.jou -source us_put/fpga/vivado_ooc_fanout_opt.tcl -tclargs hls/relu64x64_final_rf64_clk4/prj_per_layer/myproject_prj/solution1/impl/verilog us_put/fpga/reports/relu64x64_final_rf64_clk4 5.000 16 "*ir_reg_*_reg*"
```

Объединение трёх таблиц после параллельного запуска:

```cmd
python -c "import pandas as pd; files=['us_put/fpga/quant_table_final_32_rf8.csv','us_put/fpga/quant_table_final_64_rf32.csv','us_put/fpga/quant_table_final_64_rf64.csv']; pd.concat([pd.read_csv(f) for f in files], ignore_index=True).to_csv('us_put/fpga/quant_table_final.csv', index=False)"
```

### Шаблон под новую финальную модель

1. Сначала запустить `make_ip.py` **без `--no-profile`** (сохранит гистограммы `hls4ml` и выведет диапазоны слоёв + проверку переполнений). Если масштабирование в новой модели вынесено наружу, передать `--scaler <путь/к/scaler.json>` — скрипт стандартизирует входы и пересчитает все ошибки в физических единицах.
2. Адаптировать `per_layer_<name>.yaml` под фактические имена слоёв новой Keras-модели (`24`-битные веса, `18`-битные активации, достаточный `I` для линейного выхода до ReLU, `ReuseFactor: 4` на входном слое).
3. Выполнить синтез с `--synth --cosim --export --pred-out ... --save-reports ...` и убедиться в `overflow_ok = True` и `Verilog | Pass` (`SHA-256` ✓).
4. Запустить `vivado_ooc.tcl` (при отрицательном `WNS` из-за high-fanout — `vivado_ooc_opt.tcl` или пересборку HLS с `--clock-ns 4.0`), сохранить финальные отчёты и передать `hls_predictions.csv` для сквозной проверки.

---

## 9. Статус работ после финальных прогонов

* ✅ Этап 4 (`us_put/american_put_final`: `relu32x32_final_rf8`, `relu64x64_final_rf32_opt`, `relu64x64_final_rf64_clk4`) полностью выполнен: подтверждены отсутствие переполнений на `250 081` точке, `Verilog | Pass` (`SHA-256` ✓), закрытие `200 МГц` в Vivado OOC и экспорт IP-блоков (`impl/ip`).
* ✅ Финальные таблицы и описания обновлены в этом README и в [fpga/REPORT.md](fpga/REPORT.md).
* Опционально: передать `hls/relu*_final_*/hls_predictions.csv` для сквозной сверки «эталон → Keras → HLS/RTL» (и при необходимости добавить `quant_table_final.csv` в исключения `.gitignore` для фиксации в репозитории).
