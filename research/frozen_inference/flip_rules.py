"""Frozen rules of the horizontal-flip TTA arm, shared by the H600 decision and Test1000 production.

Fixed before any flip view is scored. Per-member single-view numbers are diagnostics only and
never choose a member subset, weight or context.
"""
import copy

# Train1400 DETR members whose H600 and production checkpoints are the same file.
MEMBERS = ('C3', 'C4', 'R45Final', 'R45Best', 'ECDet')
CHECKPOINT_SHA256 = {
    'C3': 'cb8e887c7579c86ac440701591efd98abe182de867f286fae692eb06d43841be',
    'C4': 'ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c',
    'R45Final': '348aa4ad93ef6cababcab583367060dfc5017ace8be4068b5df5f9a26389dcfe',
    'R45Best': 'dcb79fd7630c4f52d358128f7c11c513bef0b1417dc4cc86407aada23685e6a0',
    'ECDet': '3359122db844dfe45df396a72304b51831f56e6c7722b888bd6e5a176f0ece4b',
}
# Context additions split in place. R45 and ECDet are split inside the job.
CONTEXT_SPLIT = ('C3', 'C4')
# Pre-WBF policy of the original streams: R45/ECDet raw rows get a .001 floor; C3/C4 none.
SCORE_FLOOR = {'R45Final': .001, 'R45Best': .001, 'ECDet': .001}
# The two online-best recipes (P2+ECDet2, P13+ECDet2) and their no-Full H600 proxies.
CONTEXTS = {'P2': 'V38-dual22-control-ECDet2', 'P13': 'V38-dual44-control-ECDet2'}
GATE = {'min_delta_mAP_pp': .10, 'min_delta_AP75_pp': 0.0, 'min_delta_AP90_pp': 0.0, 'min_positive_folds': 4}
# Diagnostic warning threshold only. Actual AP differences never block execution.
SINGLE_VIEW_TOLERANCE_PP = 1.0


def unflip(rows):
    """Map [class, cx, cy, w, h, conf] rows predicted on a left-right mirrored input back to the original frame."""
    return [[r[0], 1.0 - r[1], *r[2:]] for r in rows]


def prepare(name, boxes, nms, c4_nms):
    """Apply the original stream's pre-WBF policy; the flip view of a member gets the same policy."""
    floor = SCORE_FLOOR.get(name)
    if floor is not None:
        boxes = [b for b in boxes if b.confidence >= floor]
    return nms(boxes, c4_nms if name == 'C4' else .7)


def _total(additions, job):
    return sum(float(w) for w in additions.values()) + sum(float(w) for _, w in job['r45'] + job['family'])


def split_arm(additions, job):
    """Each member keeps half its weight; its flip view gets the other half and is appended after the family.

    Returns (context additions, job) for the flip arm. Stream order of the existing members, the total WBF
    weight (which scales the native C4/Best pool), tau and replace_c3 stay unchanged.
    """
    if (job['replace_c3'] or [n for n, _ in job['family']] != ['ECDet']
            or sorted(n for n, _ in job['r45']) != ['R45Best', 'R45Final']
            or any(n not in additions for n in CONTEXT_SPLIT)):
        raise ValueError('The flip arm is frozen for V38 contexts with R45Final+R45Best and ECDet only')
    adds = {n: float(w) / 2 if n in CONTEXT_SPLIT else float(w) for n, w in additions.items()}
    arm = copy.deepcopy(job)
    arm['r45'] = [[n, float(w) / 2] for n, w in job['r45']]
    arm['family'] = [[n, float(w) / 2] for n, w in job['family']]
    arm['family'] += [[n + '_flip', float(additions[n]) / 2] for n in CONTEXT_SPLIT]
    arm['family'] += [[n + '_flip', float(w) / 2] for n, w in job['r45'] + job['family']]
    if abs(_total(additions, job) - _total(adds, arm)) > 1e-12:
        raise AssertionError('The flip split changed the total WBF weight')
    return adds, arm
