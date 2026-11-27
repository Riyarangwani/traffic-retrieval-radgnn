import os
import subprocess
import sys

root = r"C:\Users\hp\Desktop\Project\traffic-retrieval-project-new"
os.chdir(root)
cmd = [r"C:\Users\hp\AppData\Local\Python\pythoncore-3.14-64\python.exe", "scripts/prepare_dcrnn_dataset.py", "--traffic-h5", "raw/METR-LA/metr-la.h5", "--adj-pickle", "raw/METR-LA/adj_mx.pkl", "--output", "data/METR-LA", "--add-time-of-day"]
print("RUNNING", cmd)
proc = subprocess.run(cmd, capture_output=True, text=True)
print(proc.stdout)
print(proc.stderr)
print("RETURN CODE", proc.returncode)
