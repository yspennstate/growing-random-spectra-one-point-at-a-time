"""Run all checks with Python 3.10+, NumPy and SciPy. No downloads or network."""
from pathlib import Path
import subprocess
import sys
import numpy, scipy
print(f"Python {sys.version.split()[0]}   NumPy {numpy.__version__}   SciPy {scipy.__version__}", flush=True)
for program in ("examples", "check_matching", "check_small", "check_pivot", "check_sphere",
                "check_cue", "check_peaks", "check_coupling", "slice_check", "clock_demo"):
    print("\n" + program + ".py", flush=True)
    subprocess.run([sys.executable, "-E", "-B", program+".py"], cwd=Path(__file__).resolve().parent, check=True)
print("\nAll ten programs completed.", flush=True)
