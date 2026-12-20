# Отчёты Vitis HLS, RTL co-simulation, Vivado и данные для графиков

В этой папке хранятся исходные отчёты синтеза и трассировки, единые сводные таблицы и поточечные выгрузки предсказаний — всё, что нужно для независимой проверки и построения любых графиков к отчёту.

## Готовые наборы данных для графиков

| Файл / папка | Что внутри | Какие графики можно построить |
| :--- | :--- | :--- |
| [summary_all_runs.csv](summary_all_runs.csv) | Все `14` прогонов Vivado OOC (Этапы 1–4): ресурсы (`DSP`/`LUT`/`FF`/`BRAM`/`RAMB36`/`RAMB18`), тайминги (`WNS`/`TNS`/`WHS`/`WPWS`/`Fmax`), питание (`total`/`dynamic`/`static`/`T_j`), задержка, `II`, пропускная способность (`Млн/с`), `cosim` (`SHA-256`) и метрики точности | Pareto-фронты (`DSP vs Latency`, `Power vs Throughput`), диаграммы загрузки кристалла, история закрытия `200 МГц` (`WNS`/`TNS`), сравнение Этапов 1–4 |
| [quant_sweep_all.csv](quant_sweep_all.csv) | Все `30` конфигураций сетки квантизации (`ap_fixed<W, I>` и `per_layer`) по Этапам 1–4: `overflow_ok`, `quant_*` и `total_*` (`MAE`, `RMSE`, `Max`) по `price`, `delta`, `gamma`, `vega`, а также оценки Vitis HLS | Кривые «разрядность → ошибка», сравнение единой сетки vs `per_layer`, падение ошибки по этапам, демонстрация переполнения при `I <= 6` |
| `<run>/hls_predictions.csv` | `1 000` тестовых точек (`S,T,sigma,r`, `true_*`, `keras_*`, `hls_*`; на Этапах 2–3 также `near_boundary`) для всех сборок Этапов 2–4 | Parity plots (`true` vs `keras` vs `hls`), гистограммы/CDF ошибок, карты ошибок по `(S, T)` и `(S, sigma)`, сравнение `near_boundary == 1` vs остальные точки |
| `sweeps/` | `1 000`-точечные предсказания для сетки `relu64x64` (`<16,6>`, `<18,7>`, `<20,7>`, `<24,7>`) и баз `<24,7>` Этапа 3, плюс сводные таблицы проверки `relu32x32_new` на `50 000` точках (`*_50k_*_summary.csv`) | Поточечная визуализация переполнения `<16,6>` и деградации `<24,7> → <20,7> → <18,7>` vs `per_layer`, подтверждение стабильности на `50k` точках |

*(Дополнительно локально в `hls/relu32x32_new_csim50k/prj_per_layer/hls_predictions.csv` и `hls/relu32x32_new_profile/prj_ap_fixed_24_7/hls_predictions.csv` лежат полные `50 000`-точечные CSV по ~11.4 МБ; в git они не добавлены из-за объёма.)*

## Текущая структура

### Этап 1: предварительная модель `relu32x32` (`1 348` параметров)
* `relu32x32_rf8/` — `per_layer.yaml` (`RF = 4/8/8`, `200 МГц`, `WNS = +0.082 нс`, `176` DSP, `7` BRAM, `1.079 W`);
* `relu32x32_rf16/` — `per_layer.yaml` (`RF = 4/16/16`, `200 МГц`, `WNS = +0.118 нс`, `104` DSP, `21` BRAM, `0.792 W`).

*(В этих двух папках сохранены `myproject_csynth.rpt`, `timing_summary_routed.rpt`, `utilization_placed.rpt`, `power_routed.rpt`; артефакты `cosim` не сохранялись.)*

### Этап 2: обновлённые модели из `american_put_models`
* `relu32x32_new_rf8/` — `relu32x32.keras` (`per_layer_relu32x32_new.yaml`, `RF = 4/8/8`, **`200 МГц` closed**, `WNS = +0.118 нс`, `cosim Pass`, `176` DSP, `7.5` BRAM, `1.080 W`, `170 нс`);
* `relu64x64_rf32/` — базовая сборка `relu64x64.keras` (`per_layer_relu64x64.yaml`, `RF = 4/32/32`, `cosim Pass`, Vivado default: `WNS = −0.358 нс`, `1.796 W`);
* `relu64x64_rf32_opt/` — Vivado OOC с `vivado_ooc_opt.tcl` (**`200 МГц` closed**, `WNS = +0.099 нс`, `200` DSP, `35` BRAM, `1.734 W`, `285 нс`; HLS/`cosim` в `relu64x64_rf32/`);
* `relu64x64_rf64/` — базовая сборка `relu64x64.keras` (`per_layer_relu64x64.yaml`, `RF = 4/64/64`, `cosim Pass`, Vivado `vivado_ooc_opt.tcl`: `WNS = −0.279 нс`, `132` DSP, `20` BRAM, `1.054 W`);
* `relu64x64_rf64_opt/` — Vivado OOC с прицельной репликацией `*ir_reg_1109_reg*` (`vivado_ooc_fanout_opt.tcl`, `WNS = −0.031 нс`, `TNS = −0.069 нс`, `4/64 661` failing, `Fmax ≈ 198.8 МГц`, `132` DSP, `20` BRAM, `1.040 W`; HLS/`cosim` в `relu64x64_rf64/`);
* `relu64x64_rf64_clk4/` — `relu64x64.keras` (`per_layer_relu64x64.yaml`, `RF = 4/64/64`, HLS `--clock-ns 4.0`, Vivado OOC `5.000 нс`: **`200 МГц` closed**, `WNS = +0.004 нс`, `TNS = 0.000`, `cosim Pass`, `132` DSP, `20` BRAM, `1.255 W`, `445 нс`).

### Этап 3: модели `max_errors_models` (доисправленный обучающий и новый тестовый датасет)
* `relu32x32_maxerr_rf8/` — `relu32x32.keras` (`per_layer_relu32x32_maxerr.yaml`, `RF = 4/8/8`, **`200 МГц` closed**, `WNS = +0.052 нс`, `TNS = 0.000`, `cosim Pass`, `176` DSP, `7` BRAM, `1.095 W`, `170 нс`);
* `relu64x64_maxerr_rf32/` — базовая сборка `relu64x64.keras` (`per_layer_relu64x64_maxerr.yaml`, `RF = 4/32/32`, `cosim Pass`; HLS/`cosim` для `relu64x64_maxerr_rf32_opt/`);
* `relu64x64_maxerr_rf32_opt/` — Vivado OOC с `vivado_ooc_opt.tcl` (**`200 МГц` closed**, `WNS = +0.066 нс`, `TNS = 0.000`, `200` DSP, `35` BRAM, `1.760 W`, `285 нс`);
* `relu64x64_maxerr_rf64_clk4/` — `relu64x64.keras` (`per_layer_relu64x64_maxerr.yaml`, `RF = 4/64/64`, HLS `--clock-ns 4.0`, Vivado `vivado_ooc_fanout_opt.tcl` с `__none__`: `WNS = −0.049 нс`, `TNS = −0.129 нс`, `3/61 658` failing, `Fmax ≈ 198.1 МГц`, `cosim Pass`, `132` DSP, `20` BRAM, `1.219 W`, `445 нс`).

### Этап 4: финальные дообученные модели `american_put_final` (`100 000` обучающих примеров)
* `relu32x32_final_rf8/` — `relu32x32.keras` (`per_layer_relu32x32_maxerr.yaml`, `RF = 4/8/8`, **`200 МГц` closed**, `WNS = +0.112 нс`, `TNS = 0.000`, `cosim Pass`, `176` DSP, `7` BRAM, `1.103 W`, `170 нс`);
* `relu64x64_final_rf32/` — базовая сборка `relu64x64.keras` (`per_layer_relu64x64_maxerr.yaml`, `RF = 4/32/32`, `cosim Pass`; HLS/`cosim` для `relu64x64_final_rf32_opt/`);
* `relu64x64_final_rf32_opt/` — Vivado OOC с `vivado_ooc_opt.tcl` (**`200 МГц` closed**, `WNS = +0.019 нс`, `TNS = 0.000`, `200` DSP, `35.5` BRAM, `1.759 W`, `285 нс`);
* `relu64x64_final_rf64_clk4/` — `relu64x64.keras` (`per_layer_relu64x64_maxerr.yaml`, `RF = 4/64/64`, HLS `--clock-ns 4.0`, Vivado `vivado_ooc_fanout_opt.tcl` с `max_fanout=16` и `*ir_reg_*_reg*`: **`200 МГц` closed**, `WNS = +0.009 нс`, `TNS = 0.000`, `cosim Pass`, `132` DSP, `20` BRAM, `1.263 W`, `445 нс`).

## Состав файлов в папках Этапов 2–4

* `myproject_csynth.rpt` и `csynth.rpt` — отчёты синтеза Vitis HLS 2025.2;
* `myproject_cosim.rpt` — отчёт C/RTL co-simulation (`xsim`);
* `csim_results.log` и `rtl_cosim_results.log` — побайтово сверенные логи (`SHA-256`);
* `hls4ml_config.yml` — конфигурация `hls4ml`;
* `ooc_clock.xdc` — ограничение тактового сигнала для OOC-прогона;
* `timing_summary_routed.rpt`, `utilization_placed.rpt`, `power_routed.rpt` — отчёты Vivado 2025.2 (Out-of-Context);
* `hls_predictions.csv` *(Этапы 2–4)* — `1 000` строк для сквозной сверки и графиков (`S,T,sigma,r`, `true_*`, `keras_*`, `hls_*`; в Этапах 2–3 также `near_boundary`). Для `relu64x64` файлы у `rf32` и `rf64`/`rf64_clk4` в пределах одного этапа побайтово идентичны.

*(В папках `*_opt/` лежат только отчёты повторной трассировки Vivado и `ooc_clock.xdc`, так как исходный RTL/HLS не менялся.)*
