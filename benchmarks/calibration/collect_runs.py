"""Synthesise some calibration runs (here the block-RAM ones) and merge them
into benchmarks/calibration/xc7a200t.json, replacing samples of the same run;
the other samples are kept as they are."""

from digitalify.calibration import BRAM_RUNS, _save, collect, load
from digitalify.device import get_device
from digitalify.synthesis import VivadoService

RUNS = BRAM_RUNS
MAIN = "benchmarks/calibration/xc7a200t.json"
NEW = "benchmarks/calibration/xc7a200t_new.json"      # temporary, merged below

vivado = VivadoService.local(vivado_path="C:/Xilinx/2025.1/Vivado/bin/vivado.bat")
try:
    new = collect(RUNS, device="xc7a200t", vivado=vivado, parallel=3, save_to=NEW)
finally:
    vivado.close()

data = load(MAIN)
names = {r.name for r in RUNS}
samples = [s for s in data["samples"] if s["run"] not in names] + new["samples"]
_save(MAIN, get_device("xc7a200t"), samples)
print(f"{len(new['samples'])} new samples, {len(samples)} in {MAIN}")
