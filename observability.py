"""Process-local metrics. Never retain prompts, results, keys or exception text."""
from contextvars import ContextVar
from collections import deque, Counter
from functools import wraps
from threading import Lock
from time import perf_counter
import math

_active=ContextVar('agent_metrics', default=None)
_recent=deque(maxlen=500)
_lock=Lock()


def provider(event):
    row=_active.get()
    if row is not None:
        row['attempts']+=1
        row['tokens']+=event.get('total_tokens',0)
        row['provider_errors']+=int(not event.get('success'))
        row['provider_ms']+=round(event.get('seconds',0)*1000,2)


def decision(action, tool):
    row=_active.get()
    if row is not None:
        row['decisions'].append(tool if action=='tool' else action)


def measured(fn):
    @wraps(fn)
    def wrapper(*args,**kwargs):
        row=dict(status='exception',decisions=[],attempts=0,tokens=0,provider_errors=0,provider_ms=0)
        token=_active.set(row)
        start=perf_counter()
        try:
            state=fn(*args,**kwargs)
            row.update(status=state.status,task_id=state.task_id,errors=len(state.errors))
            return state
        finally:
            row['ms']=round((perf_counter()-start)*1000,3)
            _active.reset(token)
            with _lock:
                _recent.append(row)
    return wrapper


def snapshot():
    with _lock:
        rows=list(_recent)
    times=sorted(r['ms'] for r in rows)
    return dict(window=len(rows),statuses=dict(Counter(r['status'] for r in rows)),
                p95_ms=times[math.ceil(.95*len(times))-1] if times else None,
                totals={k:sum(r[k] for r in rows) for k in ('attempts','tokens','provider_errors','provider_ms')},
                recent=rows[-25:])

