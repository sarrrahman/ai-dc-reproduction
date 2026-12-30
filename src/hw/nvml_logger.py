"""Log GPU telemetry from the Windows host.  pip install -r requirements-hw.txt"""
import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import pynvml

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--duration", type=float, default=600)
ap.add_argument("--hz", type=float, default=2)
ap.add_argument("--tag", default="idle")
ap.add_argument("--room-temp-c", type=float)
a = ap.parse_args()
pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(0)
a.out.parent.mkdir(parents=True, exist_ok=True)
with a.out.open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["timestamp_utc", "tag", "power_w", "temp_c", "sm_mhz", "mem_mhz", "gpu_util_pct",
                "vram_mib", "room_temp_c"])
    start = nxt = time.monotonic()
    while time.monotonic() - start < a.duration:
        w.writerow([datetime.now(timezone.utc).isoformat(), a.tag,
                    pynvml.nvmlDeviceGetPowerUsage(h) / 1000,
                    pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU),
                    pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_GRAPHICS),
                    pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM),
                    pynvml.nvmlDeviceGetUtilizationRates(h).gpu,
                    round(pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20), a.room_temp_c])
        f.flush()
        nxt += 1 / a.hz
        time.sleep(max(0, nxt - time.monotonic()))
pynvml.nvmlShutdown()
print("saved", a.out)
