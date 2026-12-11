import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
PYTHON_EXE = sys.executable

scripts = [
    'extract_db_metrics.py',
    'benchmark_recognition.py',
    'benchmark_latency.py',
    'benchmark_bandwidth.py',
    'generate_paper_plots.py'
]

print('=' * 60)
print('RUNNING ALL HSFAS BENCHMARKS (DYNAMIC RELATIVE PATHS)')
print('=' * 60)

for script in scripts:
    path = os.path.join(SCRIPT_DIR, script)
    print(f'\n[RUNNING] {script}...')
    res = subprocess.run([PYTHON_EXE, path], cwd=BASE_DIR)
    if res.returncode != 0:
        print(f'[ERROR] {script} failed with exit code {res.returncode}')
        sys.exit(res.returncode)

print('\n' + '=' * 60)
print('ALL BENCHMARKS SUCCESSFULLY RUN! ASSETS IN output/')
print('=' * 60)
