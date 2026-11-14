"""Host-side pipeline runner: executes jobs queued by the gateway (UI "Run", drift alerts) with `dvc repro`.

Queue: logs/pipeline_queue.jsonl (appended by the gateway). State: logs/pipeline_jobs.json (written only here).
Logs: logs/jobs/<id>.log. Jobs run one at a time.
"""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUEUE, STATE, LOGS = ROOT / 'logs/pipeline_queue.jsonl', ROOT / 'logs/pipeline_jobs.json', ROOT / 'logs/jobs'
ENV = {
    **os.environ,
    'PUSHGATEWAY_URL': os.environ.get('PUSHGATEWAY_URL', 'localhost:9091'),
    'MLFLOW_DISABLE_AGENT_HINT': '1',
}


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def save_state(state):
    tmp = STATE.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE)  # atomic: the gateway never reads a half-written file


def command(job):
    if job['target'] == 'all':
        return ['dvc', 'repro']
    return (
        ['dvc', 'repro', '--force', '--single-item', job['target']]
        if job.get('force')
        else ['dvc', 'repro', job['target']]
    )


def run(job, state):
    LOGS.mkdir(parents=True, exist_ok=True)
    cmd, t0 = command(job), time.time()
    state[job['id']] = {**job, 'state': 'running', 'cmd': ' '.join(cmd), 'started': t0}
    save_state(state)
    with open(LOGS / f"{job['id']}.log", 'w') as log:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=ENV).returncode
    state[job['id']].update(
        state='succeeded' if rc == 0 else 'failed',
        exit_code=rc,
        finished=time.time(),
        duration_s=round(time.time() - t0, 1),
    )
    save_state(state)


def main():
    print(f'pipeline worker watching {QUEUE}', flush=True)
    while True:
        state = load_state()
        jobs = [json.loads(ln) for ln in QUEUE.read_text().splitlines() if ln.strip()] if QUEUE.exists() else []
        for job in jobs:
            if job['id'] not in state:
                print(f"running {job['id']}: {job['target']} ({job.get('reason', '')})", flush=True)
                run(job, state)
        time.sleep(2)


if __name__ == '__main__':
    main()
