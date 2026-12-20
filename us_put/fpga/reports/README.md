# Отчёты Vitis HLS, RTL co-simulation и Vivado

В этой папке хранятся исходные отчёты синтеза и трассировки, чтобы все цифры в [us_put/README.md](../../README.md) и [REPORT.md](../REPORT.md) были напрямую подтверждены логами инструментов.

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
* `timing_summary_routed.rpt`, `utilization_placed.rpt`, `power_routed.rpt` — отчёты Vivado 2025.2 (Out-of-Context).

*(В папках `*_opt/` лежат только отчёты повторной трассировки Vivado и `ooc_clock.xdc`, так как исходный RTL/HLS не менялся.)*
