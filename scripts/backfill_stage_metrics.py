"""Push stage metrics for stages that ran before the Pushgateway existed.

Duration = last run block in logs/<stage>.log (ingest: its report); throughput from reports.
"""

import json
import re
import sys
from datetime import datetime
from pathlib import Path
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

ROOT = Path(__file__).resolve().parents[1]
URL = sys.argv[1] if len(sys.argv) > 1 else 'localhost:9091'
STAGES = {
    'label_sim': 'label_sim',
    'ingest': 'ingest',
    'validate': 'validate',
    'split': 'split',
    'eval_baseline': 'evaluate',
}
report = lambda name: json.loads((ROOT / f'reports/{name}.json').read_text())


def last_block(log, gap_s=30):
    ts = [
        datetime.strptime(m, '%Y-%m-%d %H:%M:%S')
        for m in re.findall(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', log.read_text(), re.M)
    ]
    i = len(ts) - 1
    while i > 0 and (ts[i] - ts[i - 1]).total_seconds() < gap_s:
        i -= 1
    return (ts[-1] - ts[i]).total_seconds()


for stage, logname in STAGES.items():
    reg = CollectorRegistry()
    dur = report('ingest')['total_s'] if stage == 'ingest' else last_block(ROOT / f'logs/{logname}.log')
    tp = {
        'ingest': {k: report('ingest')[k] for k in ('frames_s', 'mb_s')},
        'label_sim': {'frames_s': report('label_sim')['total']['frames'] / max(dur, 1)},
    }.get(stage, {})
    Gauge('coneops_stage_duration_seconds', 'stage wall time', ['stage'], registry=reg).labels(stage).set(dur)
    Gauge('coneops_stage_status', '1 ok / 0 failed', ['stage'], registry=reg).labels(stage).set(1)
    g = Gauge('coneops_stage_throughput', 'stage throughput', ['stage', 'unit'], registry=reg)
    for unit, v in tp.items():
        g.labels(stage, unit).set(v)
    push_to_gateway(URL, job=f'coneops_{stage}', registry=reg)
    print(stage, dur, tp)
