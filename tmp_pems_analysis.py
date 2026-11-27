from pathlib import Path
import subprocess
import sys

root = Path('runs')
for run_dir in sorted(root.iterdir()):
    if not run_dir.is_dir() or not run_dir.name.startswith('pems_'):
        continue
    analysis = run_dir / 'analysis.json'
    if analysis.exists():
        print(f'OK {run_dir.name}')
        continue
    metrics = run_dir / 'metrics.json'
    predictions = run_dir / 'predictions.npz'
    if not metrics.exists() or not predictions.exists():
        print(f'SKIP {run_dir.name}: missing metrics or predictions')
        continue
    print(f'Generating {run_dir.name}')
    completed = subprocess.run([
        sys.executable,
        'scripts/analyze_results.py',
        '--runs',
        str(run_dir),
    ], cwd='.')
    print(f'  rc={completed.returncode}')
    print(f'  analysis_exists={analysis.exists()}')
