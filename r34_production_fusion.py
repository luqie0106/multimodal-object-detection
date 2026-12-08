"""R34 candidate-only production arms; native streams are NMS70 exactly once."""
from postproc_eval import fuse
from r38_r39_credit import credited

ARMS = ('replace', 'add4', 'share2')


def streams(per, weights, new, arm):
    if len(per) != len(weights) or len(per) != 19 or sum(weights) != 20.5:
        raise ValueError('Expected complete ordered V16 post-NMS streams')
    if arm == 'replace':
        return [*per[:-1], new], list(weights)
    if arm == 'add4':
        return [*per, new], [*weights, 4]
    if arm == 'share2':
        return [*per, new], [*weights[:-1], 2, 2]
    raise ValueError('Unknown R34 arm: ' + arm)


def predict(per, weights, new, arm, head):
    members, ww = streams(per, weights, new, arm)
    return credited(fuse(members, .75, ww), per[-3], per[-2], head)
