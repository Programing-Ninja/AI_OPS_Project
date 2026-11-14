"""Timestamped logging to logs/<stage>.log and stderr."""

import logging
import sys
from .config import ROOT


def get_logger(name):
    """Logger writing to logs/<name>.log and stderr."""
    (ROOT / 'logs').mkdir(exist_ok=True)
    fmt = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s')
    log = logging.getLogger(name)
    if not log.handlers:
        for h in (logging.StreamHandler(sys.stderr), logging.FileHandler(ROOT / 'logs' / f'{name}.log')):
            h.setFormatter(fmt)
            log.addHandler(h)
        log.setLevel(logging.INFO)
        log.propagate = False
    return log
