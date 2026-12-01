#!/usr/bin/env python3
"""
Прогон модели через hls4ml с разными разрядностями (квантизация после обучения).

Пункт 5 плана недели 3 (Георгий — ПЛИС):
  5a. включить профилирование hls4ml -> диапазоны весов и выходов по слоям
  5b. конвертировать с лучшей настройкой и разрядностью <16,6>, <12,4>, <10,4>, <8,3>
  5c. для каждой — C-симуляция на model/test_points.csv, ошибки, ресурсы, задержка
  5d. итог — таблица «разрядность — ошибка по выходам — ресурсы — задержка»

Примеры:
  # отладка на случайной сети 2x16 и сгенерированных точках
  python make_ip.py --debug

  # профилирование + C-симуляция (быстро)
  python make_ip.py --model model/model.keras --points model/test_points.csv

  # полный прогон с синтезом (~1-2 ч)
  python make_ip.py --model model/model.keras --points model/test_points.csv --synth

  # полный прогон + cosim для лучшего варианта
  python make_ip.py --model model/model.keras --points model/test_points.csv --synth --cosim
"""
import argparse
import os
import sys
import json
import shutil
import subprocess

import numpy as np
import pandas as pd

DEFAULT_INPUT_COLS_US = ["S", "T", "sigma", "r"]
DEFAULT_INPUT_COLS_EU = ["s_over_k", "T", "r", "sigma"]
INPUT_COLS = DEFAULT_INPUT_COLS_US
OUTPUT_COLS = ["price", "delta", "gamma", "vega"]

# Рабочие пороги ошибки из плана (в физических единицах, K = 1)
THRESHOLDS = {"price": 1e-3, "delta": 1e-2}

# (всего бит, целых бит) — из плана недели 3, пункт 5b
DEFAULT_PRECISIONS = [(16, 6), (12, 4), (10, 4), (8, 3)]


# ----------------------------------------------------------------------------
# Патчи hls4ml для Windows и Keras 3
# ----------------------------------------------------------------------------
def find_vitis_tool():
    """
    Ищет vitis_hls / vitis-run на Windows или Linux.
    Возвращает (cmd_path, tool_type) или (None, None).
    где tool_type: 'vitis_hls', 'vitis-run', 'vivado_hls'
    """
    # 1. Поиск в PATH
    tool_names = [
        ("vitis_hls", "vitis_hls"),
        ("vitis_hls.bat", "vitis_hls"),
        ("vitis-run", "vitis-run"),
        ("vitis-run.bat", "vitis-run"),
        ("vivado_hls", "vivado_hls"),
        ("vivado_hls.bat", "vivado_hls"),
    ]
    for name, ttype in tool_names:
        found = shutil.which(name)
        if found:
            return found, ttype

    # 2. Поиск через переменные среды XILINX
    env_vars = [
        ("XILINX_HLS", "vitis_hls"),
        ("XILINX_VITIS", "vitis_hls"),
        ("XILINX_VIVADO", "vivado_hls"),
    ]
    for ev, ttype in env_vars:
        ev_dir = os.environ.get(ev)
        if ev_dir and os.path.exists(ev_dir):
            for fname in ["vitis_hls.bat", "vitis_hls.exe", "vitis_hls",
                          "vitis-run.bat", "vitis-run",
                          "vivado_hls.bat", "vivado_hls.exe", "vivado_hls"]:
                fpath = os.path.join(ev_dir, "bin", fname)
                if os.path.exists(fpath):
                    actual_type = "vitis-run" if "vitis-run" in fname else ("vivado_hls" if "vivado_hls" in fname else "vitis_hls")
                    return fpath, actual_type

    # 3. Стандартные пути установки Xilinx / AMD на Windows (C:\AMDDesignTools, C:\Xilinx, D:\Xilinx)
    if sys.platform == "win32":
        import glob
        patterns = [
            (r"C:\AMDDesignTools\*\Vitis\bin\vitis-run.bat", "vitis-run"),
            (r"C:\AMDDesignTools\*\Vitis\bin\vitis_hls.bat", "vitis_hls"),
            (r"C:\AMDDesignTools\*\Vitis_HLS\bin\vitis_hls.bat", "vitis_hls"),
            (r"C:\AMDDesignTools\*\Vivado\bin\vivado_hls.bat", "vivado_hls"),
            (r"C:\Xilinx\Vitis_HLS\*\bin\vitis_hls.bat", "vitis_hls"),
            (r"C:\Xilinx\Vitis\*\bin\vitis_hls.bat", "vitis_hls"),
            (r"C:\Xilinx\Vitis\*\bin\vitis-run.bat", "vitis-run"),
            (r"C:\Xilinx\Vivado\*\bin\vivado_hls.bat", "vivado_hls"),
            (r"D:\AMDDesignTools\*\Vitis\bin\vitis-run.bat", "vitis-run"),
            (r"D:\AMDDesignTools\*\Vitis\bin\vitis_hls.bat", "vitis_hls"),
            (r"D:\AMDDesignTools\*\Vitis_HLS\bin\vitis_hls.bat", "vitis_hls"),
            (r"D:\AMDDesignTools\*\Vivado\bin\vivado_hls.bat", "vivado_hls"),
            (r"D:\Xilinx\Vitis_HLS\*\bin\vitis_hls.bat", "vitis_hls"),
            (r"D:\Xilinx\Vitis\*\bin\vitis_hls.bat", "vitis_hls"),
            (r"D:\Xilinx\Vitis\*\bin\vitis-run.bat", "vitis-run"),
            (r"D:\Xilinx\Vivado\*\bin\vivado_hls.bat", "vivado_hls"),
        ]
        for pat, ttype in patterns:
            matches = glob.glob(pat)
            if matches:
                matches.sort()
                return matches[-1], ttype

    return None, None


def patch_vitis_backend():
    """
    Патч hls4ml VitisBackend для корректного вызова синтеза на Windows.
    По умолчанию hls4ml вызывает 'vitis-run --tcl build_prj.tcl --mode hls'.
    На Windows 'vitis-run' отсутствует как отдельная команда,
    вместо нее используется 'vitis_hls.bat -f build_prj.tcl'.
    """
    try:
        from hls4ml.backends.vitis.vitis_backend import VitisBackend
        from hls4ml.report import parse_vivado_report
        from pathlib import Path
    except ImportError:
        return

    def windows_build(
        self,
        model,
        reset=False,
        csim=True,
        synth=True,
        cosim=False,
        validation=False,
        export=False,
        vsynth=False,
        fifo_opt=False,
        log_to_stdout=True,
    ):
        vitis_cmd, tool_type = find_vitis_tool()
        if not vitis_cmd:
            msg = (
                "\n" + "=" * 70 + "\n"
                "[ОШИБКА СИНТЕЗА] Исполняемый файл Vitis HLS не найден!\n\n"
                "Ошибка '\"vitis-run\" не является внутренней или внешней командой' возникает потому,\n"
                "что hls4ml по умолчанию вызывает 'vitis-run' (Linux), тогда как в Windows\n"
                "для синтеза используется 'vitis_hls' (vitis_hls.bat).\n\n"
                "Шаги настройки окружения для запуска синтеза Vitis HLS на Windows:\n"
                "  1. Убедитесь, что установлена среда AMD/Xilinx Vitis (или Vitis HLS 2020.2 - 2024.x).\n"
                "  2. Запустите 'Vitis HLS Command Prompt' из меню Пуск, либо выполните в терминале:\n"
                r"       call C:\Xilinx\Vitis_HLS\<версия>\settings64.bat" + "\n"
                r"     или (для Unified Vitis):" + "\n"
                r"       call C:\Xilinx\Vitis\<версия>\settings64.bat" + "\n"
                "  3. Либо вручную добавьте путь к утилите в PATH:\n"
                r"       set PATH=C:\Xilinx\Vitis_HLS\<версия>\bin;%PATH%" + "\n\n"
                "  После настройки станет доступна команда 'vitis_hls', и синтез запустится.\n"
                + "=" * 70
            )
            raise RuntimeError(msg)

        cmd_dir = os.path.dirname(vitis_cmd)
        if cmd_dir and cmd_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cmd_dir + os.pathsep + os.environ.get("PATH", "")

        build_opts = (
            'array set opt {\n'
            f'    reset      {int(reset)}\n'
            f'    csim       {int(csim)}\n'
            f'    synth      {int(synth)}\n'
            f'    cosim      {int(cosim)}\n'
            f'    validation {int(validation)}\n'
            f'    export     {int(export)}\n'
            f'    vsynth     {int(vsynth)}\n'
            f'    fifo_opt   {int(fifo_opt)}\n'
            '}\n'
        )

        tcl_path = Path(model.config.get_output_dir()) / 'build_opt.tcl'
        with open(tcl_path, 'w') as file:
            file.write(build_opts)

        if tool_type == "vitis-run":
            build_command = f'"{vitis_cmd}" --tcl build_prj.tcl --mode hls'
        elif tool_type == "vivado_hls":
            build_command = f'"{vitis_cmd}" -f build_prj.tcl'
        else:
            # vitis_hls
            build_command = f'"{vitis_cmd}" -f build_prj.tcl'

        output_dir = model.config.get_output_dir()
        stdout_log = os.path.join(output_dir, 'build_stdout.log')
        stderr_log = os.path.join(output_dir, 'build_stderr.log')

        stdout_target = None if log_to_stdout else open(stdout_log, 'w')
        stderr_target = None if log_to_stdout else open(stderr_log, 'w')

        try:
            process = subprocess.Popen(
                build_command, shell=True, cwd=output_dir, stdout=stdout_target, stderr=stderr_target, text=True
            )
            process.communicate()

            if process.returncode != 0:
                raise Exception(f'Build failed for {model.config.get_project_name()}. See logs for details.')
        finally:
            if not log_to_stdout:
                stdout_target.close()
                stderr_target.close()

        return parse_vivado_report(output_dir)

    VitisBackend.build = windows_build


def patch_profiling():
    """
    Патч hls4ml.model.profiling.activations_keras для совместимости с Keras 3.
    В Keras 3 у Sequential модели нет model.input, что приводило к ошибке
    'The layer sequential has never been called and thus has no defined input'.
    """
    try:
        import hls4ml.model.profiling as prof
        from tensorflow import keras
    except ImportError:
        return

    def patched_activations_keras(model, X, fmt='longform', plot='boxplot'):
        layers = [layer for layer in model.layers if not isinstance(layer, keras.layers.InputLayer)]
        model_inputs = getattr(model, 'inputs', None)
        if not model_inputs:
            model_inputs = getattr(model, 'input', None)
        try:
            outputs = prof._get_outputs(layers, X, model_inputs)
        except Exception:
            # Fallback для eager/subclassed моделей
            outputs = []
            curr = X
            for layer in model.layers:
                curr = layer(curr)
                if not isinstance(layer, keras.layers.InputLayer):
                    outputs.append(curr.numpy() if hasattr(curr, 'numpy') else np.array(curr))

        outputs = dict(zip([layer.name for layer in model.layers if not isinstance(layer, keras.layers.InputLayer)], outputs))
        data = [] if fmt == 'summary' else {'x': [], 'weight': []}
        for layer_name, y in outputs.items():
            print(f'   {layer_name}')
            y = np.asarray(y).flatten()
            y = np.abs(y[y != 0])
            if len(y) == 0:
                print(f'Activations for {layer_name} are only zeros, ignoring.')
                continue
            if fmt == 'longform':
                import pandas
                data['x'].extend(y.tolist())
                data['weight'].extend([layer_name for _ in range(len(y))])
            elif fmt == 'summary':
                data.append(prof.array_to_summary(y, fmt=plot))
                data[-1]['weight'] = layer_name

        if fmt == 'longform':
            import pandas
            data = pandas.DataFrame(data)
        return data

    prof.activations_keras = patched_activations_keras


def patch_windows_compile():
    """
    Патч hls4ml для Windows:
    1. На Windows cmd.exe падает на вызове './build_lib.sh' (кракозябры '.' не является командой).
       Заменяем вызов на прямую компиляцию C++ через MinGW g++.
    2. Добавляет пути к DLL MinGW (libstdc++, libgcc) в os.add_dll_directory,
       чтобы Python 3.8+ на Windows мог загрузить собранную .so/.dll через ctypes.
    """
    if sys.platform != "win32":
        return

    # Добавляем пути к DLL MinGW
    mingw_dirs = [
        r"C:\msys64\mingw64\bin",
        r"C:\msys64\ucrt64\bin",
        r"C:\Program Files\Git\mingw64\bin",
    ]
    for mdir in mingw_dirs:
        if os.path.exists(mdir):
            try:
                os.add_dll_directory(mdir)
            except (AttributeError, OSError):
                pass
            if mdir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = mdir + os.pathsep + os.environ.get("PATH", "")

    try:
        from hls4ml.backends.fpga.fpga_backend import FPGABackend
    except ImportError:
        return

    def windows_compile(self, model):
        out_dir = model.config.get_output_dir()
        prj_name = model.config.get_project_name()
        stamp = model.config.get_config_value("Stamp")

        # Ищем g++
        gxx = shutil.which("g++")
        if not gxx:
            for cand in [r"C:\msys64\mingw64\bin\g++.exe", r"C:\msys64\ucrt64\bin\g++.exe"]:
                if os.path.exists(cand):
                    gxx = cand
                    break

        if not gxx:
            raise RuntimeError(
                "Не найден компилятор g++ (MinGW/MSYS2).\n"
                "Убедитесь, что g++ есть в PATH (например, C:\\msys64\\mingw64\\bin)."
            )

        basedir = os.path.abspath(out_dir).replace("\\", "/")
        weights_dir = f'"{basedir}/firmware/weights"'
        inc = "-Ifirmware/ap_types/"
        cflags = ["-O3", "-std=c++11"]

        c1 = [gxx] + cflags + [inc, f"-DWEIGHTS_DIR={weights_dir}", "-c", f"firmware/{prj_name}.cpp", "-o", f"{prj_name}.o"]
        c2 = [gxx] + cflags + [inc, f"-DWEIGHTS_DIR={weights_dir}", "-c", f"{prj_name}_bridge.cpp", "-o", f"{prj_name}_bridge.o"]
        c3 = [gxx, "-O3", "-shared", f"{prj_name}.o", f"{prj_name}_bridge.o", "-o", f"firmware/{prj_name}-{stamp}.so"]

        for cmd in [c1, c2, c3]:
            res = subprocess.run(cmd, cwd=out_dir, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"[C compile error]:\n{res.stderr}")
                raise Exception(f'Failed to compile project "{prj_name}": {res.stderr.strip()}')

        # Очистка промежуточных объектных файлов
        for obj in [f"{prj_name}.o", f"{prj_name}_bridge.o"]:
            p = os.path.join(out_dir, obj)
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

        lib_name = os.path.abspath(f"{out_dir}/firmware/{prj_name}-{stamp}.so").replace("\\", "/")
        return lib_name

    FPGABackend.compile = windows_compile

    try:
        import ctypes
        import platform
        from hls4ml.model.graph import ModelGraph

        def windows_graph_compile(self):
            lib_name = self.config.backend.compile(self)
            if self._top_function_lib is not None:
                if platform.system() == 'Linux':
                    libdl_libs = ['libdl.so', 'libdl.so.2']
                    for libdl in libdl_libs:
                        try:
                            dlclose_func = ctypes.CDLL(libdl).dlclose
                            dlclose_func.argtypes = [ctypes.c_void_p]
                            dlclose_func.restype = ctypes.c_int
                            dlclose_func(self._top_function_lib._handle)
                            break
                        except Exception:
                            continue
                elif platform.system() == 'Darwin':
                    dlclose_func = ctypes.CDLL('libc.dylib').dlclose
                    dlclose_func.argtypes = [ctypes.c_void_p]
                    dlclose_func.restype = ctypes.c_int
                    dlclose_func(self._top_function_lib._handle)
                elif platform.system() == 'Windows':
                    try:
                        ctypes.windll.kernel32.FreeLibrary(ctypes.c_void_p(self._top_function_lib._handle))
                    except Exception:
                        pass
            self._top_function_lib = ctypes.cdll.LoadLibrary(lib_name)

        ModelGraph._compile = windows_graph_compile
    except ImportError:
        pass


# Применяем патчи при импорте
patch_windows_compile()
patch_vitis_backend()
patch_profiling()


# ----------------------------------------------------------------------------
# Данные и модель
# ----------------------------------------------------------------------------
def build_debug_model():
    """Случайная сеть 2x16 (как в лучшей настройке из пункта 3) для отладки."""
    from tensorflow import keras

    return keras.Sequential(
        [
            keras.layers.Input(shape=(4,)),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(4),
        ]
    )


def make_debug_points(model, n=1000, seed=0):
    """Случайные точки в диапазонах из плана + ответы float-модели."""
    rng = np.random.default_rng(seed)
    X = np.column_stack(
        [
            rng.uniform(0.7, 1.3, n),   # s_over_k
            rng.uniform(0.05, 2.0, n),  # T
            rng.uniform(0.1, 0.6, n),   # sigma
            rng.uniform(0.0, 0.1, n),   # r
        ]
    ).astype("float32")
    y = model.predict(X, verbose=0)
    return X, y


def resolve_input_cols(columns, requested_cols=None):
    """Определяет список и порядок входных столбцов для CSV."""
    cols_set = set(columns)
    if requested_cols:
        cols = [c.strip() for c in requested_cols.split(",") if c.strip()]
        missing = [c for c in cols if c not in cols_set]
        if missing:
            sys.exit(
                f"В CSV не найдены столбцы {missing} из --input-cols. "
                f"Доступные столбцы: {list(columns)}"
            )
        return cols

    for preset in (DEFAULT_INPUT_COLS_US, DEFAULT_INPUT_COLS_EU):
        if all(c in cols_set for c in preset):
            return list(preset)

    sys.exit(
        f"Не удалось автоматически определить входные столбцы в CSV (доступны: {list(columns)}). "
        f"Передайте их явно через --input-cols, например: --input-cols S,T,sigma,r"
    )


def load_points(path, model, input_cols=None):
    """
    Читает CSV с тестовыми точками.
    Входы берутся из input_cols (или определяются автоматически для US/EU).
    Возвращает кортеж (X, y_float, y_true):
      - y_float: эталонные ответы исходной float32-модели Keras (для оценки потерь от квантования);
      - y_true:  истинные значения из CSV (если есть столбцы put_price/price, delta, gamma, vega),
                 иначе None.
    """
    df = pd.read_csv(path)
    cols = resolve_input_cols(df.columns, input_cols) if (input_cols is None or isinstance(input_cols, str)) else list(input_cols)
    X = df[cols].to_numpy(dtype="float32")
    y_float = model.predict(X, verbose=0)

    price_col = "put_price" if "put_price" in df.columns else ("price" if "price" in df.columns else None)
    target_cols = [price_col, "delta", "gamma", "vega"] if price_col else []
    if target_cols and all(c in df.columns for c in target_cols):
        y_true = df[target_cols].to_numpy(dtype="float64")
    else:
        y_true = None

    return X, y_float, y_true


# ----------------------------------------------------------------------------
# Профилирование hls4ml (пункт 5a)
# ----------------------------------------------------------------------------
def run_profiling(model, hls_model, X, out_dir):
    """
    Запускает профилирование:
    1. Показывает диапазоны весов и выходов (активаций) по слоям.
    2. Если доступен hls4ml.model.profiling (требует seaborn + matplotlib),
       строит гистограммы и сохраняет CSV.
    """
    print("\n>>> Профилирование hls4ml (пункт 5a плана)...")

    profile_dir = os.path.join(out_dir, "profiling")
    os.makedirs(profile_dir, exist_ok=True)

    # --- 1. Диапазоны весов по слоям (работает всегда) ---
    print("\n  [1/3] Диапазоны весов по слоям:")
    for layer in model.layers:
        weights = layer.get_weights()
        if weights:
            w = weights[0]
            b = weights[1] if len(weights) > 1 else None
            print(f"    {layer.name}:")
            print(f"      W: min={w.min():.6f}, max={w.max():.6f}, "
                  f"absmax={np.abs(w).max():.6f}, std={w.std():.6f}")
            if b is not None:
                print(f"      b: min={b.min():.6f}, max={b.max():.6f}, "
                      f"absmax={np.abs(b).max():.6f}")

    # --- 2. Диапазоны активаций (выходов) по слоям (работает всегда) ---
    print("\n  [2/3] Диапазоны выходов (активаций) по слоям:")
    try:
        from tensorflow import keras
        # В Keras 3 у Sequential модели нет model.input, используем model.inputs
        model_inputs = model.inputs if (hasattr(model, 'inputs') and model.inputs) else getattr(model, 'input', None)
        layer_outputs = [layer.output for layer in model.layers if hasattr(layer, 'output')]
        if model_inputs is not None and layer_outputs:
            debug_model = keras.Model(inputs=model_inputs, outputs=layer_outputs)
            activations = debug_model.predict(X[:500], verbose=0)
            if not isinstance(activations, list):
                activations = [activations]
            named_layers = [l for l in model.layers if hasattr(l, 'output')]
            for layer, act in zip(named_layers, activations):
                print(f"    {layer.name}: min={act.min():.6f}, max={act.max():.6f}, "
                      f"absmax={np.abs(act).max():.6f}, std={act.std():.6f}")
        else:
            curr = X[:500]
            for layer in model.layers:
                curr = layer(curr)
                act = curr.numpy() if hasattr(curr, 'numpy') else np.array(curr)
                print(f"    {layer.name}: min={act.min():.6f}, max={act.max():.6f}, "
                      f"absmax={np.abs(act).max():.6f}, std={act.std():.6f}")
    except Exception as e:
        print(f"    [warn] расчет выходов: {e}")

    # --- 3. Встроенный hls4ml profiling (графики и таблицы) ---
    print("\n  [3/3] Встроенное профилирование hls4ml:")
    try:
        from hls4ml.model.profiling import numerical
        result = numerical(model=model, hls_model=hls_model, X=X[:500])

        if isinstance(result, tuple) and len(result) >= 2:
            wp, wph = result[0], result[1]
            if hasattr(wp, 'to_csv'):
                wp.to_csv(os.path.join(profile_dir, "profile_weights.csv"), index=False)
                print(f"    Сохранено: {os.path.join(profile_dir, 'profile_weights.csv')}")
            if len(result) >= 4:
                ap = result[2]
                if hasattr(ap, 'to_csv'):
                    ap.to_csv(os.path.join(profile_dir, "profile_activations.csv"), index=False)
                    print(f"    Сохранено: {os.path.join(profile_dir, 'profile_activations.csv')}")
            if hasattr(wp, 'savefig') and wp is not None:
                wp.savefig(os.path.join(profile_dir, "weights_histogram.png"), dpi=150, bbox_inches="tight")
                print(f"    График весов: {os.path.join(profile_dir, 'weights_histogram.png')}")
            elif hasattr(wph, 'savefig') and wph is not None:
                wph.savefig(os.path.join(profile_dir, "weights_histogram.png"), dpi=150, bbox_inches="tight")
                print(f"    График весов: {os.path.join(profile_dir, 'weights_histogram.png')}")
            if len(result) >= 3 and hasattr(result[2], 'savefig') and result[2] is not None:
                result[2].savefig(os.path.join(profile_dir, "activations_histogram.png"), dpi=150, bbox_inches="tight")
                print(f"    График активаций: {os.path.join(profile_dir, 'activations_histogram.png')}")
            elif len(result) >= 4 and hasattr(result[3], 'savefig') and result[3] is not None:
                result[3].savefig(os.path.join(profile_dir, "activations_histogram.png"), dpi=150, bbox_inches="tight")
                print(f"    График активаций: {os.path.join(profile_dir, 'activations_histogram.png')}")
    except ImportError as ie:
        if "seaborn" in str(ie):
            print("    [инфо] Для красивых графиков hls4ml выполните: pip install seaborn")
        else:
            print(f"    [инфо] hls4ml.model.profiling: {ie}")
    except Exception as e:
        print(f"    [инфо] hls4ml.model.profiling: {e}")

    print(">>> Профилирование завершено.\n")


# ----------------------------------------------------------------------------
# hls4ml конфигурация и конвертация
# ----------------------------------------------------------------------------
def make_config(model, width, integer, accum_extra, reuse, strategy, clock_ns,
                per_layer_yaml=None):
    """
    Создаёт конфиг hls4ml.
    Если per_layer_yaml задан, загружает per-layer precision из YAML-файла.
    Иначе использует единую разрядность для всех слоёв.
    """
    import hls4ml

    config = hls4ml.utils.config_from_keras_model(
        model, granularity="name", backend="Vitis"
    )
    config["Model"]["ReuseFactor"] = reuse
    config["Model"]["Strategy"] = strategy

# --- Per-layer precision (из YAML) ---
    if per_layer_yaml:
        import yaml
        with open(per_layer_yaml, encoding="utf-8") as f:
            layer_precs = yaml.safe_load(f) or {}

        known_layers = set(config["LayerName"].keys())
        unknown = [k for k in layer_precs if k not in known_layers]
        if unknown:
            print(f"  [warn] Слои из YAML не найдены в модели: {unknown}")
            print(f"  [info] Доступные слои в модели: {list(known_layers)}")

        for name, lcfg in config["LayerName"].items():
            prec = lcfg.setdefault("Precision", {})
            layer_rf = reuse
            layer_strategy = strategy
            if name in layer_precs:
                entry = layer_precs[name]
                if isinstance(entry, dict):
                    if "table_size" in entry:
                        lcfg["table_size"] = entry["table_size"]
                    if "ReuseFactor" in entry:
                        layer_rf = entry["ReuseFactor"]
                    if "Strategy" in entry:
                        layer_strategy = entry["Strategy"]
                    src = entry.get("Precision", entry)
                    for key, val in src.items():
                        if key not in ("table_size", "ReuseFactor", "Strategy", "Precision"):
                            prec[key] = val
                print(f"  [per-layer] {name}: {prec}, RF={layer_rf}")
            lcfg["ReuseFactor"] = layer_rf
            if layer_strategy != strategy:
                lcfg["Strategy"] = layer_strategy
        return config

    # --- Единая разрядность ---
    fixed = f"ap_fixed<{width},{integer}>"
    accum = f"ap_fixed<{width + accum_extra},{integer + accum_extra // 2}>"

    for name, lcfg in config["LayerName"].items():
        prec = lcfg.setdefault("Precision", {})
        for key in ("weight", "bias", "result"):
            if key in prec or key == "result":
                prec[key] = fixed
        if "accum" in prec:
            prec["accum"] = accum
        lcfg["ReuseFactor"] = reuse
    return config


def convert(model, config, out_dir, part, clock_ns, tb_in=None, tb_out=None):
    import hls4ml

    kwargs = {}
    if tb_in is not None:
        kwargs["input_data_tb"] = tb_in
        kwargs["output_data_tb"] = tb_out
    return hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=out_dir,
        backend="Vitis",
        part=part,
        clock_period=clock_ns,
        io_type="io_stream",
        **kwargs,
    )


def parse_report(report):
    """Достаёт ресурсы и задержку из отчёта HLS."""
    if not isinstance(report, dict):
        return {}
    cs = report.get("CSynthesisReport", report)

    def pct(used, avail):
        try:
            return round(100.0 * float(used) / float(avail), 1)
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    return {
        "latency_cycles_best": cs.get("BestLatency"),
        "latency_cycles_worst": cs.get("WorstLatency"),
        "interval_cycles": cs.get("IntervalMax"),
        "est_clock_ns": cs.get("EstimatedClockPeriod"),
        "DSP": cs.get("DSP"),
        "DSP_%": pct(cs.get("DSP"), cs.get("AvailableDSP")),
        "LUT": cs.get("LUT"),
        "LUT_%": pct(cs.get("LUT"), cs.get("AvailableLUT")),
        "FF": cs.get("FF"),
        "FF_%": pct(cs.get("FF"), cs.get("AvailableFF")),
        "BRAM_18K": cs.get("BRAM_18K"),
        "BRAM_%": pct(cs.get("BRAM_18K"), cs.get("AvailableBRAM_18K")),
    }


def _cleanup_sim_dir(out_dir):
    """Удаляет папку sim перед cosim, чтобы обойти ошибку блокировки [COSIM 212-366] на Windows."""
    sim_dir = os.path.join(out_dir, "myproject_prj", "solution1", "sim")
    if not os.path.exists(sim_dir):
        return

    def _on_rm_error(func, path, exc_info):
        try:
            os.chmod(path, 0o700)
            func(path)
        except OSError:
            pass

    shutil.rmtree(sim_dir, onerror=_on_rm_error)
    if os.path.exists(sim_dir):
        print(
            f"  [warn] Не удалось полностью очистить {sim_dir} "
            "(возможно, файлы открыты в Vivado/xsim)."
        )


def _load_existing_table(table_path, append=False):
    """Загружает существующую CSV-таблицу один раз перед циклом при --append."""
    if not append or not os.path.exists(table_path):
        return None
    try:
        return pd.read_csv(table_path)
    except Exception as e:
        print(f"  [warn] Не удалось дочитать {table_path} для --append ({e}); перезаписываем.")
        return None


def _save_table(rows, table_path, base_df=None):
    """Сохраняет сводную таблицу в CSV, объединяя с base_df при наличии."""
    df_new = pd.DataFrame(rows)
    if base_df is not None and not base_df.empty:
        df_new = pd.concat([base_df, df_new], ignore_index=True)
    df_new.to_csv(table_path, index=False)


# ----------------------------------------------------------------------------
# Основной прогон
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--model", help="файл Keras (.keras / .h5)")
    ap.add_argument("--points", help="CSV с тестовыми точками (model/test_points.csv)")
    ap.add_argument("--input-cols", default=None,
                    help='порядок входных столбцов CSV через "," '
                         '(по умолчанию автоопределение: S,T,sigma,r или s_over_k,T,r,sigma)')
    ap.add_argument("--debug", action="store_true",
                    help="случайная сеть 2x16 и сгенерированные точки")
    ap.add_argument("--precisions", default="16,6;12,4;10,4;8,3",
                    help='список "бит,целых" через ";" (по умолчанию 16,6;12,4;10,4;8,3)')
    ap.add_argument("--per-layer", default=None,
                    help="YAML-файл с per-layer precision (вместо единой разрядности)")
    ap.add_argument("--accum-extra", type=int, default=8,
                    help="на сколько бит аккумулятор шире весов (по умолчанию 8)")
    ap.add_argument("--reuse", type=int, default=2,
                    help="ReuseFactor (по умолчанию 2 — лучшая настройка из п.3)")
    ap.add_argument("--strategy", default="Resource", choices=["Latency", "Resource"])
    ap.add_argument("--part", default="xc7z020clg400-1")
    ap.add_argument("--clock-ns", type=float, default=5.0,
                    help="период такта, нс (5.0 = 200 МГц)")
    ap.add_argument("--out", default="hls", help="папка для проектов hls4ml")
    ap.add_argument("--table", default=None,
                    help="CSV для сводной таблицы (по умолчанию eu_put/fpga/quant_table.csv "
                         "или us_put/fpga/quant_table.csv в зависимости от --model)")
    ap.add_argument("--append", action="store_true",
                    help="дописать новые строки к существующему --table вместо перезаписи")
    ap.add_argument("--y-std", default=None,
                    help="4 числа через запятую: масштаб денормировки выходов "
                         "(price,delta,gamma,vega). "
                         "Нужно, если в CSV выходы нормированы; ошибки пересчитаются "
                         "в физические единицы")
    ap.add_argument("--no-profile", action="store_true",
                    help="пропустить профилирование (пункт 5a)")
    ap.add_argument("--synth", action="store_true",
                    help="после C-симуляции сделать синтез — ресурсы и задержка (долго)")
    ap.add_argument("--cosim", action="store_true",
                    help="со-симуляция для подтверждения задержки (включает --synth)")
    ap.add_argument("--export", action="store_true",
                    help="экспортировать IP-блок для Vivado в impl/ip (включает --synth)")
    ap.add_argument("--no-reset", action="store_true",
                    help="не пересоздавать solution1 с нуля при запуске Vitis HLS")
    args = ap.parse_args()

    if args.cosim or args.export:
        args.synth = True

    if not args.table:
        model_norm = os.path.normpath(args.model or "").replace("\\", "/")
        if "eu_put" in model_norm.split("/"):
            args.table = "eu_put/fpga/quant_table.csv"
        else:
            args.table = "us_put/fpga/quant_table.csv"

    # --- модель и точки ---
    y_true = None
    if args.debug:
        model = build_debug_model()
        X, y_ref = make_debug_points(model)
        print("[debug] случайная сеть 2x16 (как лучшая настройка), "
              "сгенерированные точки: цифры ошибок для отчёта НЕ годятся")
    else:
        if not args.model or not args.points:
            sys.exit("Нужны --model и --points (или --debug)")
        from tensorflow import keras
        model = keras.models.load_model(args.model, compile=False)
        X, y_ref, y_true = load_points(args.points, model, input_cols=args.input_cols)

    print(f"Точек: {len(X)}, входов: {X.shape[1]}, выходов: {y_ref.shape[1]}")

    y_scale = np.ones(y_ref.shape[1], dtype="float64")
    if args.y_std:
        y_scale = np.array([float(v) for v in args.y_std.split(",")])
        if y_true is not None:
            print("[warn] Передан --y-std (внешняя нормировка выходов без y_mean): "
                  "сквозная ошибка против истины из CSV отключена, считаем только потери квантования.")
            y_true = None

    float_mae = {}
    if y_true is not None:
        base_err = np.abs(y_ref.astype("float64") - y_true)
        print("\n--- Базовая точность исходной модели float32 (vs истина из CSV) ---")
        for i, name in enumerate(OUTPUT_COLS[: base_err.shape[1]]):
            mae = float(base_err[:, i].mean())
            max_e = float(base_err[:, i].max())
            float_mae[name] = mae
            thr_info = ""
            if name in THRESHOLDS:
                ok = "✓" if mae <= THRESHOLDS[name] else "✗"
                thr_info = f" vs лимит {THRESHOLDS[name]} -> {ok}"
            print(f"  {name:>5}: MAE={mae:.6f}, max={max_e:.6f}{thr_info}")

    if args.per_layer:
        run_items = [("per_layer", "per_layer", None, None)]
    else:
        run_items = [
            (f"ap_fixed_{w}_{i}", f"<{w},{i}>", w, i)
            for w, i in (tuple(int(v) for v in p.split(",")) for p in args.precisions.split(";"))
        ]

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.dirname(args.table) or ".", exist_ok=True)

    # данные для тестбенча (нужны для cosim)
    tb_in = tb_out = None
    if args.synth:
        tb_in = os.path.join(args.out, "tb_input.npy")
        tb_out = os.path.join(args.out, "tb_output.npy")
        np.save(tb_in, X)
        np.save(tb_out, y_ref)

    if not args.synth:
        print("\n[info] Ресурсы и задержка не считаются. "
              "Добавьте --synth для полной таблицы (пункт 5c плана).")

    base_df = _load_existing_table(args.table, append=args.append)
    rows = []
    profiling_done = False

    for tag, label, width, integer in run_items:
        out_dir = os.path.join(args.out, f"prj_{tag}")
        print(f"\n{'='*60}")
        print(f"=== {label} -> {out_dir}")
        print(f"{'='*60}")

        config = make_config(model, width, integer, args.accum_extra,
                             args.reuse, args.strategy, args.clock_ns,
                             per_layer_yaml=args.per_layer)
        hls_model = convert(model, config, out_dir, args.part, args.clock_ns,
                            tb_in, tb_out)

        # --- Профилирование (пункт 5a) — один раз, для первой разрядности ---
        if not profiling_done and not args.no_profile:
            run_profiling(model, hls_model, X, args.out)
            profiling_done = True

        # --- C-симуляция (пункт 5c) ---
        print("Компиляция C-модели...")
        hls_model.compile()
        print("C-симуляция (predict)...")
        y_hls = hls_model.predict(np.ascontiguousarray(X)).reshape(y_ref.shape)

        # 1. Чистая потеря от квантования: |y_hls - y_float32|
        quant_err = np.abs(y_hls.astype("float64") - y_ref.astype("float64")) * y_scale
        # 2. Сквозная ошибка ПЛИС против истинных значений из CSV: |y_hls - y_true|
        total_err = np.abs(y_hls.astype("float64") - y_true) if y_true is not None else None

        row = {
            "precision": label,
            "reuse": args.reuse,
            "strategy": args.strategy,
        }
        for i, name in enumerate(OUTPUT_COLS[: quant_err.shape[1]]):
            row[f"quant_mae_{name}"] = float(quant_err[:, i].mean())
            row[f"quant_max_{name}"] = float(quant_err[:, i].max())
            if total_err is not None:
                row[f"total_mae_{name}"] = float(total_err[:, i].mean())
                row[f"total_max_{name}"] = float(total_err[:, i].max())

        # Проверка лимитов ML (по итоговой MAE, если есть истина в CSV; иначе по quant_max)
        for name, thr in THRESHOLDS.items():
            if total_err is not None and f"total_mae_{name}" in row:
                row[f"ok_{name}"] = row[f"total_mae_{name}"] <= thr
            elif f"quant_max_{name}" in row:
                row[f"ok_{name}"] = row[f"quant_max_{name}"] <= thr

        # --- синтез / cosim / export (пункт 5c — ресурсы, задержка и IP) ---
        if args.synth:
            print("Синтез HLS (может занять 10-30 мин)...")
            if args.cosim:
                _cleanup_sim_dir(out_dir)
            try:
                report = hls_model.build(
                    reset=not args.no_reset,
                    csim=args.cosim,
                    synth=True,
                    cosim=args.cosim,
                    validation=False,
                    export=args.export,
                )
                row.update(parse_report(report))
                if row.get("latency_cycles_worst") not in (None, "", "undef"):
                    try:
                        cycles = float(row["latency_cycles_worst"])
                        row["latency_ns"] = cycles * args.clock_ns
                        if row.get("est_clock_ns") not in (None, "", "undef"):
                            row["latency_est_ns"] = round(cycles * float(row["est_clock_ns"]), 2)
                    except ValueError:
                        pass
                if args.export:
                    ip_dir = os.path.join(out_dir, "myproject_prj", "solution1", "impl", "ip")
                    print(f"  [IP экспортирован -> {ip_dir}]")
            except RuntimeError as e:
                print(f"\n{e}\n")
                print("[инфо] Синтез пропущен (Vitis HLS не найден). Таблица заполняется без ресурсов и задержки.")
                args.synth = False

        rows.append(row)

        # Вывод строки
        print("\nРезультат:")
        for k, v in row.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6f}")
            else:
                print(f"  {k}: {v}")

        # сохраняем после каждой разрядности
        _save_table(rows, args.table, base_df=base_df)
        print(f"  [сохранено -> {args.table}]")

    # --- Итоговая таблица (пункт 5d) ---
    df = pd.DataFrame(rows)
    print(f"\n{'='*60}")
    print("=== ИТОГ (пункт 5d): разрядность — ошибка — ресурсы — задержка")
    print(f"{'='*60}")
    with pd.option_context("display.max_columns", None, "display.width", 200,
                           "display.float_format", "{:.6f}".format):
        print(df.to_string(index=False))

    # Проверка порогов
    if y_true is not None:
        print("\n--- Лимиты ML (итоговая MAE vs истина) + потеря от квантования ---")
        for _, row in df.iterrows():
            prec = row["precision"]
            for name, thr in THRESHOLDS.items():
                t_col = f"total_mae_{name}"
                q_mae_col = f"quant_mae_{name}"
                q_max_col = f"quant_max_{name}"
                if t_col in row and pd.notna(row[t_col]):
                    t_mae = row[t_col]
                    delta_mae = t_mae - float_mae[name]
                    ok = "✓" if t_mae <= thr else "✗"
                    print(
                        f"  {prec:>9} | {name:>5}: total_MAE={t_mae:.6f} "
                        f"(float32={float_mae[name]:.6f}, Δ={delta_mae:+.6f}) | "
                        f"quant: MAE={row[q_mae_col]:.6f}, max={row[q_max_col]:.6f} | "
                        f"лимит {thr} -> {ok}"
                    )
    else:
        print("\n--- Проверка порогов (только потеря от квантования, истины в CSV нет) ---")
        for _, row in df.iterrows():
            prec = row["precision"]
            for name, thr in THRESHOLDS.items():
                q_mae_col = f"quant_mae_{name}"
                q_max_col = f"quant_max_{name}"
                if q_max_col in row and pd.notna(row[q_max_col]):
                    ok = "✓" if row[q_max_col] <= thr else "✗"
                    print(
                        f"  {prec:>9} | {name:>5}: quant_MAE={row[q_mae_col]:.6f}, "
                        f"quant_max={row[q_max_col]:.6f} vs {thr} -> {ok}"
                    )

    print(f"\nТаблица сохранена: {args.table}")

    if not args.synth:
        print("\n[подсказка] Для ресурсов и задержки: добавьте --synth")
    if not args.cosim:
        print("[подсказка] Для подтверждения задержки cosim (п.6 плана): добавьте --cosim")
    if not args.export:
        print("[подсказка] Для упаковки IP-блока для Vivado (impl/ip): добавьте --export")


if __name__ == "__main__":
    main()
