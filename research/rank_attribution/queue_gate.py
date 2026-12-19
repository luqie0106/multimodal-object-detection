"""Standalone CPU windows only. Never pauses, resumes or holds GPU ownership."""
import argparse
import json
from pathlib import Path

TERMINAL={'done','failed','interrupted','cancelled','skipped','blocked'}


def available(q):
    """An existing precise owner hold or a queue fully drained naturally."""
    p=q.get('pause_policy');tasks=q.get('tasks')
    if not isinstance(tasks,list) or not isinstance(p,dict) or q.get('release_fence'):
        return None
    if any(t['status'] not in TERMINAL|{'queued'} for t in tasks):
        return None
    if q.get('paused') is True and p.get('manual') is True and p.get('system') is None:
        return 'existing_owner_manual_hold'
    if q.get('paused') is False and p.get('manual') is False and p.get('system') is None and all(t['status'] in TERMINAL for t in tasks):
        return 'native_queue_drained'
    return None


def read_and_require(path):
    kind=available(json.loads(Path(path).read_bytes()))
    if kind is None:raise RuntimeError('native GPU queue is not naturally drained or in an existing exact owner hold; no CPU start')
    return kind

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('state');a=p.parse_args();print(read_and_require(a.state))
