"""Run VIT-Ped training jobs with one process per GPU (Kaggle 2 x T4). Resumable (finished runs are skipped) and time-budgeted: no new job is
started after `budget_s` seconds so the notebook can still collect and save results before the session limit."""
import os
import subprocess
import sys
import time

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_jobs(jobs, runs_dir, n_gpus=2, budget_s=None, log_dir=None):
    """jobs: list of (name, [train.py args]) in priority order. Output dir of a job = <runs_dir>/<name>."""
    log_dir = log_dir or os.path.join(runs_dir, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    t0, running, queue = time.time(), {}, list(jobs)
    env_base = dict(os.environ, PYTHONPATH=PKG_PARENT + os.pathsep + os.environ.get('PYTHONPATH', ''))
    n_gpus = max(1, n_gpus)
    while queue or running:
        for gpu in range(n_gpus):
            if gpu in running or not queue:
                continue
            if budget_s and time.time() - t0 > budget_s:
                print(f'[budget] {budget_s / 3600:.1f} h used: {len(queue)} jobs not started', flush=True)
                queue.clear()
                break
            name, args = queue.pop(0)
            out = os.path.join(runs_dir, name)
            if os.path.exists(os.path.join(out, 'metrics.json')):
                print(f'[skip] {name}')
                continue
            cmd = [sys.executable, '-m', 'vitped.train', '--out', out, *map(str, args)]
            env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu))
            running[gpu] = (subprocess.Popen(cmd, stdout=open(os.path.join(log_dir, name + '.log'), 'w'), stderr=subprocess.STDOUT,
                                             env=env, cwd=PKG_PARENT), name)
            print(f'[start] {name} on GPU {gpu}', flush=True)
        for gpu, (p, name) in list(running.items()):
            if p.poll() is not None:
                print(f'[done]  {name} exit={p.returncode}  ({(time.time() - t0) / 60:.0f} min elapsed)', flush=True)
                if p.returncode != 0:
                    print(open(os.path.join(log_dir, name + '.log')).read()[-2500:])
                del running[gpu]
        time.sleep(5)
