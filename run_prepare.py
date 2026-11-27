import runpy
import sys
sys.argv = [
    'prepare_dcrnn_dataset.py',
    '--traffic-h5', 'raw/METR-LA/metr-la.h5',
    '--adj-pickle', 'raw/METR-LA/adj_mx.pkl',
    '--output', 'data/METR-LA',
    '--add-time-of-day',
]
runpy.run_path('scripts/prepare_dcrnn_dataset.py', run_name='__main__')
