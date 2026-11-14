import json

PANELS = [  # (title, type, [(expr, legend)], unit, width)
    (
        'Requests / s by status',
        'timeseries',
        [('sum by (status) (rate(coneops_requests_total{endpoint="/predict"}[1m]))', '{{status}}')],
        'reqps',
        8,
    ),
    (
        'Gateway latency p50 / p95',
        'timeseries',
        [
            ('histogram_quantile(0.5, sum by (le) (rate(coneops_request_latency_seconds_bucket[1m])))', 'p50'),
            ('histogram_quantile(0.95, sum by (le) (rate(coneops_request_latency_seconds_bucket[1m])))', 'p95'),
        ],
        's',
        8,
    ),
    (
        'Backend latency p95 by backend',
        'timeseries',
        [
            (
                'histogram_quantile(0.95, sum by (le, backend) (rate(coneops_backend_latency_seconds_bucket[1m])))',
                '{{backend}}',
            ),
            ('histogram_quantile(0.95, sum by (le) (rate(coneops_infer_seconds_bucket[1m])))', 'onnx run'),
        ],
        's',
        8,
    ),
    ('Input drift (PSI, alert > 0.2)', 'timeseries', [('coneops_drift_psi', '{{feature}}')], 'none', 12),
    (
        'Detections / s by class',
        'timeseries',
        [('sum by (cls) (rate(coneops_detections_total[1m]))', '{{cls}}')],
        'none',
        6,
    ),
    (
        'Median confidence by class',
        'timeseries',
        [('histogram_quantile(0.5, sum by (le, cls) (rate(coneops_confidence_bucket[5m])))', '{{cls}}')],
        'percentunit',
        6,
    ),
    ('Served model version', 'stat', [('coneops_model_version', '{{backend}}')], 'none', 4),
    (
        'Error rate (5xx)',
        'stat',
        [
            (
                'sum(rate(coneops_requests_total{status=~"5.."}[5m]))'
                ' / clamp_min(sum(rate(coneops_requests_total[5m])), 1e-9)',
                'errors',
            )
        ],
        'percentunit',
        4,
    ),
    ('Firing alerts', 'stat', [('count(ALERTS{alertstate="firing"}) or vector(0)', 'alerts')], 'none', 4),
    ('Pipeline stage duration', 'bargauge', [('coneops_stage_duration_seconds', '{{stage}}')], 's', 8),
    ('Pipeline stage throughput', 'bargauge', [('coneops_stage_throughput', '{{stage}} {{unit}}')], 'none', 8),
    ('Pipeline stage status (1 ok / 0 failed)', 'stat', [('coneops_stage_status', '{{stage}}')], 'none', 8),
    (
        'Laptop GPU utilisation / temperature',
        'timeseries',
        [('coneops_gpu_util_percent', 'util %'), ('coneops_gpu_temp_c', 'temp °C')],
        'none',
        8,
    ),
    (
        'Jetson temperature / GPU load',
        'timeseries',
        [('coneops_jetson_temp_c', 'temp °C'), ('coneops_jetson_gpu_util * 100', 'GPU %')],
        'none',
        8,
    ),
    (
        'MLflow + nginx request rate',
        'timeseries',
        [('sum(rate(mlflow_http_request_total[1m]))', 'mlflow'), ('rate(nginx_http_requests_total[1m])', 'nginx')],
        'reqps',
        8,
    ),
    (
        'Host CPU busy',
        'timeseries',
        [('1 - avg(rate(node_cpu_seconds_total{mode="idle"}[1m]))', 'cpu')],
        'percentunit',
        12,
    ),
    ('Host memory available', 'timeseries', [('node_memory_MemAvailable_bytes', 'available')], 'bytes', 12),
]

panels, x, y = [], 0, 0
for i, (title, typ, targets, unit, w) in enumerate(PANELS):
    if x + w > 24:
        x, y = 0, y + 8
    panels.append(
        {
            'id': i + 1,
            'title': title,
            'type': typ,
            'datasource': {'type': 'prometheus', 'uid': 'prom'},
            'gridPos': {'x': x, 'y': y, 'w': w, 'h': 8},
            'fieldConfig': {
                'defaults': {
                    'unit': unit,
                    **(
                        {
                            'thresholds': {
                                'mode': 'absolute',
                                'steps': [{'color': 'green', 'value': None}, {'color': 'red', 'value': 0.2}],
                            },
                            'custom': {'thresholdsStyle': {'mode': 'line'}},
                        }
                        if 'PSI' in title
                        else {}
                    ),
                },
                'overrides': [],
            },
            'targets': [
                {
                    'refId': chr(65 + j),
                    'expr': e,
                    'legendFormat': l,
                    'datasource': {'type': 'prometheus', 'uid': 'prom'},
                }
                for j, (e, l) in enumerate(targets)
            ],
        }
    )
    x += w
json.dump(
    {
        'uid': 'coneops',
        'title': 'ConeOps',
        'refresh': '5s',
        'time': {'from': 'now-30m', 'to': 'now'},
        'schemaVersion': 39,
        'panels': panels,
    },
    open('monitoring/grafana/dashboards/coneops.json', 'w'),
    indent=1,
)
