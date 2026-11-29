"""
power_logger.py - sample GPU power, energy, clocks and temperature every 50 ms.

Columns: power_W = NVML's standard (averaged) power reading; power_inst_W = the
instantaneous power field (Hopper + recent drivers; empty where unsupported);
energy_mJ = the cumulative hardware energy counter (the main energy value, see parse.py).
clk_reasons = WHY the driver is holding the SM clock below its maximum, as a bit mask
(NVML "clocks event reasons"): 0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal,
0x40 HW thermal, 0x80 HW power brake, 0x2 application/locked clocks, 0x1 GPU idle.
parse.py turns it into the share of samples limited by power and by temperature.

usage:  python power_logger.py <out.csv> [gpu_index] [interval_s]
Stops cleanly on SIGTERM / Ctrl+C. Started and stopped by common.py.
"""
import csv
import signal
import sys
import time

import pynvml  # pip install nvidia-ml-py

try:
    import psutil
    psutil.cpu_percent(None)
except Exception:  # psutil missing -> CPU column stays empty
    psutil = None

out_path = sys.argv[1]
gpu = int(sys.argv[2]) if len(sys.argv) > 2 else 0
interval = float(sys.argv[3]) if len(sys.argv) > 3 else 0.05

running = True


def _stop(*_):
    global running
    running = False


signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)

pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(gpu)


# instantaneous power field (NVML_FI_DEV_POWER_INSTANT = 186), unit mW
FI_POWER_INST = getattr(pynvml, "NVML_FI_DEV_POWER_INSTANT", 186)
_inst_ok = True


def power_inst_w():
    global _inst_ok
    if not _inst_ok:
        return float("nan")
    try:
        v = pynvml.nvmlDeviceGetFieldValues(h, [FI_POWER_INST])[0]
        if getattr(v, "nvmlReturn", 0) != 0:
            raise pynvml.NVMLError(v.nvmlReturn)
        return v.value.uiVal / 1000.0
    except Exception:
        _inst_ok = False          # not supported: stop asking, column stays empty
        return float("nan")


_reasons_fn = (getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
               or getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None))


def clk_reasons():
    try:
        return int(_reasons_fn(h)) if _reasons_fn else -1
    except Exception:
        return -1


def energy_mj():
    try:
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(h)   # mJ since driver load
    except pynvml.NVMLError:
        return float("nan")


with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["t", "power_W", "power_inst_W", "energy_mJ", "sm_MHz", "mem_MHz", "temp_C",
                "mem_used_GB", "power_limit_W", "gpu_util_pct", "cpu_pct", "clk_reasons"])
    n = 0
    next_t = time.time()
    while running:
        w.writerow([
            f"{time.time():.3f}",
            pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0,
            power_inst_w(),
            energy_mj(),
            pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM),
            pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
            pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
            round(pynvml.nvmlDeviceGetMemoryInfo(h).used / 1e9, 3),
            pynvml.nvmlDeviceGetEnforcedPowerLimit(h) / 1000.0,
            pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
            psutil.cpu_percent(None) if psutil else float("nan"),
            clk_reasons(),
        ])
        n += 1
        if n % 20 == 0:
            f.flush()
        # fixed-rate schedule: the NVML calls take a few ms, so sleep only the REST of the
        # interval (a plain sleep(interval) would drift to ~55-60 ms between samples)
        next_t += interval
        time.sleep(max(0.0, next_t - time.time()))

pynvml.nvmlShutdown()
