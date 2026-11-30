"""Synthesise the branching-network calibration runs and merge them into
benchmarks/calibration/xc7a200t.json (the other runs are kept as they are)."""

from digitalify.calibration import DAG_RUNS, _save, collect, load
from digitalify.device import get_device
from digitalify.synthesis import VivadoService

MAIN = "benchmarks/calibration/xc7a200t.json"
NEW = "benchmarks/calibration/xc7a200t_dag.json"      # temporary, merged below

vivado = VivadoService.local(vivado_path="C:/Xilinx/2025.1/Vivado/bin/vivado.bat")
try:
    new = collect(DAG_RUNS, device="xc7a200t", vivado=vivado, parallel=3, save_to=NEW)
finally:
    vivado.close()

data = load(MAIN)
cases = {r.case for r in DAG_RUNS}
samples = [s for s in data["samples"] if s["case"] not in cases] + new["samples"]
_save(MAIN, get_device("xc7a200t"), samples)
print(f"{len(new['samples'])} new samples, {len(samples)} in {MAIN}")
