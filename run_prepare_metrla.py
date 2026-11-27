import subprocess
import sys
cmd = [sys.executable, 'scripts/prepare_dcrnn_dataset.py', '--traffic-h5', 'raw/METR-LA/metr-la.h5', '--adj-pickle', 'raw/METR-LA/adj_mx.pkl', '--output', 'data/METR-LA', '--add-time-of-day']
print('RUNNING', cmd)
proc = subprocess.run(cmd, capture_output=True, text=True)
print(proc.stdout)
print(proc.stderr)
print('RETURN', proc.returncode)
