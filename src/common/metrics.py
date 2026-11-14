"""Pipeline stage instrumentation pushed to the Prometheus Pushgateway."""

import os
import time
from contextlib import contextmanager
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway


@contextmanager
def stage_metrics(stage, log):
    """Time a pipeline stage and push duration/throughput/status to the Pushgateway (no-op without PUSHGATEWAY_URL)."""
    out, t0, ok = {}, time.time(), 0
    try:
        yield out
        ok = 1
    finally:
        out['duration_s'] = time.time() - t0
        url = os.environ.get('PUSHGATEWAY_URL')
        if url:
            reg = CollectorRegistry()
            Gauge('coneops_stage_duration_seconds', 'stage wall time', ['stage'], registry=reg).labels(stage).set(
                out['duration_s']
            )
            Gauge('coneops_stage_status', '1 ok / 0 failed', ['stage'], registry=reg).labels(stage).set(ok)
            g = Gauge('coneops_stage_throughput', 'stage throughput', ['stage', 'unit'], registry=reg)
            for unit, v in out.get('throughput', {}).items():
                g.labels(stage, unit).set(v)
            try:
                push_to_gateway(url, job=f'coneops_{stage}', registry=reg)
            except OSError as e:
                log.warning('pushgateway unreachable: %s', e)
