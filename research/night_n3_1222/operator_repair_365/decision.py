"""Pure N3b decision: callers must independently verify every declared archive digest."""
import json
from decimal import Decimal

POOLS = ('P13E2', 'P2E2')
CUTS = ('0.75', '0.85')
ACTIVE = ('queued', 'running', 'paused', 'restarting')
CLOSED = ('SCORED_COMPLETE', 'WHOLE_GROUP_NOT_STARTED_AND_WITHDRAWN', 'INDEPENDENT_TECHNICAL_CLOSURE')


def parse(content):
    def strict(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('duplicate JSON key')
        return obj

    def illegal(t):
        raise ValueError('nonfinite JSON: '+t)

    return json.loads(content, object_pairs_hook=strict, parse_float=Decimal, parse_constant=illegal)


def decide(receipt, upstream, budget, production_due):
    """No I/O, no q, no time measurements, no side effects, never kills work."""
    try:
        if receipt is None:
            return 'WAIT_RESULTS'
        if (not isinstance(receipt, dict) or receipt.get('schema')!='N3A_E05_PROVENANCE_GATE_V1'
                or type(receipt.get('allow_conditionally')) is not bool or type(receipt.get('unknown')) is not int):
            return 'ERROR_RECEIPT'
        p, clusters = receipt['pools'], receipt['source_clusters']
        if set(p) != set(POOLS) or set(clusters) != set(POOLS):
            return 'ERROR_RECEIPT'
        ds, extra, unknown = [], [], []
        for pool in POOLS:
            row = p[pool]
            d = row['delta_pp']
            if type(d) not in (Decimal, int) or not Decimal(d).is_finite() or not -100 <= d <= 100:
                return 'ERROR_RECEIPT'
            ds.append(d)
            bins = clusters[pool]
            if set(bins) != set(CUTS):
                return 'ERROR_RECEIPT'
            for cut in CUTS:
                cell = bins[cut]
                a, u = cell['known_true_extra_winners'], cell['unknown_relevant']
                if type(a) is not int or a < 0 or type(u) is not int or u < 0:
                    return 'ERROR_RECEIPT'
                extra.append(a)
                unknown.append(u)
        if sum(unknown)!=receipt['unknown'] or (receipt.get('decision')!='ALLOW_CONDITIONALLY' and receipt['allow_conditionally']):
            return 'ERROR_RECEIPT'
        if any(unknown):
            return ('WAIT_ATTRIBUTION' if receipt.get('decision') == 'HOLD_INCOMPLETE_OR_AMBIGUOUS'
                    else 'ERROR_RECEIPT')
        if all(d <= 0 for d in ds) and not any(extra):
            if receipt.get('decision') == 'WAIT_SCIENTIFIC_TAKEOVER_BOUNDARY':
                return 'WAIT_ATTRIBUTION'
            return ('SKIP_SCIENCE' if receipt.get('decision') == 'STOP_BOTH_NONPOSITIVE_AND_ZERO_TRUE_CLUSTER_WINS'
                    else 'ERROR_RECEIPT')
        if receipt.get('decision')!='ALLOW_CONDITIONALLY' or receipt['allow_conditionally'] is not True:
            return 'ERROR_RECEIPT'
        if set(upstream) != {'N1a','N1b','N2a','N2b'} or any(v not in CLOSED for v in upstream.values()):
            return 'WAIT_PRIORITY_PLAN'
        if type(production_due) is not bool or production_due:
            return 'WAIT_PRODUCTION'
        if budget is None:
            return 'WAIT_BUDGET'
        vals = tuple(budget.get(k) for k in ('remaining_seconds','whole_group_seconds','available_bytes','whole_group_bytes','disk_floor_bytes'))
        if any(type(v) is not int or v < 0 for v in vals) or vals[1] == 0 or vals[3] == 0 or vals[4] < 10*1024**3:
            return 'ERROR_BUDGET'
        avail_s, required_s, avail_disk, required_disk, floor_disk = vals
        if (budget.get('time_budget_waived') is not True and avail_s < required_s) or avail_disk < required_disk+floor_disk:
            return 'WAIT_WHOLE_GROUP_BUDGET'
        return 'NOMINATE_R5'
    except (TypeError, KeyError, AttributeError, ValueError):
        return 'ERROR_RECEIPT'
