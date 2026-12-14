"""Run pedgraph command-line jobs with one process per GPU (Kaggle 2 x T4). Resumable by the jobs themselves (outputs are skipped / overwritten per job)."""
import os
import subprocess
import sys
import time

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_cmds(jobs, log_dir, n_gpus=2):
    """jobs: list of (name, module, [args]) in priority order; each runs as `python -m module args` pinned to one GPU."""
    os.makedirs(log_dir, exist_ok=True)
    t0, running, queue = time.time(), {}, list(jobs)
    env_base = dict(os.environ, PYTHONPATH=PKG_PARENT + os.pathsep + os.environ.get('PYTHONPATH', ''))
    n_gpus = max(1, n_gpus)
    while queue or running:
        for gpu in range(n_gpus):
            if gpu in running or not queue:
                continue
            name, module, args = queue.pop(0)
            cmd = [sys.executable, '-m', module, *map(str, args)]
            env = dict(env_base, CUDA_VISIBLE_DEVICES=str(gpu))
            running[gpu] = (subprocess.Popen(cmd, stdout=open(os.path.join(log_dir, name + '.log'), 'w'), stderr=subprocess.STDOUT, env=env,
                                             cwd=PKG_PARENT), name)
            print(f'[start] {name} on GPU {gpu}', flush=True)
        for gpu, (p, name) in list(running.items()):
            if p.poll() is not None:
                print(f'[done]  {name} exit={p.returncode}  ({(time.time() - t0) / 60:.0f} min elapsed)', flush=True)
                if p.returncode != 0:
                    print(open(os.path.join(log_dir, name + '.log')).read()[-2500:])
                del running[gpu]
        time.sleep(5)
