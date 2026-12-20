# Отчёты Vitis HLS, RTL co-simulation и Vivado

В этой папке хранятся финальные артефакты синтеза и трассировки, чтобы результаты в отчёте и `README.md` были полностью подтверждены исходными логами инструментов.

## Текущая структура

### Предварительная модель `relu32x32` (1 348 параметров)
* `relu32x32_rf8/` — `per_layer.yaml` (`RF = 4/8/8`, 200 МГц);
* `relu32x32_rf16/` — `per_layer.yaml` (`RF = 4/16/16`, 200 МГц).

### Обновлённые модели из `american_put_models`
* `relu32x32_new_rf8/` — обновлённая `relu32x32.keras` (`per_layer_relu32x32_new.yaml`, `RF = 4/8/8`, **200 МГц closed**, `WNS = +0.118 нс`, `cosim Pass`, 176 DSP, 1.080 W);
* `relu64x64_rf32/` — базовая сборка `relu64x64.keras` (`per_layer_relu64x64.yaml`, `RF = 4/32/32`, `cosim Pass`, Vivado default: `WNS = −0.358 нс`);
* `relu64x64_rf32_opt/` — Vivado OOC с `vivado_ooc_opt.tcl` (**200 МГц closed**, `WNS = +0.099 нс`, 200 DSP, 35 BRAM, 1.734 W);
* `relu64x64_rf64/` — базовая сборка `relu64x64.keras` (`per_layer_relu64x64.yaml`, `RF = 4/64/64`, `cosim Pass`, Vivado `vivado_ooc_opt.tcl`: `WNS = −0.279 нс`, 132 DSP, 20 BRAM, 1.054 W);
* `relu64x64_rf64_opt/` — Vivado OOC с прицельной репликацией `*ir_reg_1109_reg*` (`vivado_ooc_fanout_opt.tcl`, `WNS = −0.031 нс`, `TNS = −0.069 нс`, `4/64 661` failing, `Fmax ≈ 198.8 МГц`, 132 DSP, 20 BRAM, 1.040 W);
* `relu64x64_rf64_clk4/` — `relu64x64.keras` (`per_layer_relu64x64.yaml`, `RF = 4/64/64`, HLS `--clock-ns 4.0`, Vivado OOC `5.000 нс`: **200 МГц closed**, `WNS = +0.004 нс`, `TNS = 0.000`, `cosim Pass`, 132 DSP, 20 BRAM, 1.255 W, `88–89` тактов = `445 нс`).

В каждой папке финальных прогонов сохранены:
* `myproject_csynth.rpt` — отчёт синтеза Vitis HLS 2025.2;
* `myproject_cosim.rpt` — отчёт C/RTL co-simulation (`xsim`);
* `csim_results.log` и `rtl_cosim_results.log` — побайтово сверенные логи (`SHA-256`);
* `hls4ml_config.yml` — конфигурация `hls4ml`;
* `timing_summary_routed.rpt`, `utilization_placed.rpt`, `power_routed.rpt` — отчёты Vivado 2025.2 (Out-of-Context).
