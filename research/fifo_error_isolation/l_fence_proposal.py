"""Pure review helper for a separate fresh L release: never imported by the FIFO."""
TERMINAL=('done','failed','interrupted','skipped','cancelled','blocked')
NAMES=('astra-codetr-b50-e20-20261218a','p2-medoid-lb-realhs-20261218a')

def order_only_l(q,new_id,release_audit):
    """Replace old queue-order assertions only, leaving identity_check unchanged.

    release_audit must come from a read-only, fresh live check before launch.
    Pinned new helper+release manifest authorize exactly which old units/TX
    rows were checked, not an unverified argument from a general caller.
    """
    t=q['tasks']
    pos=[i for i,x in enumerate(t) if x['spec']['id']==new_id]
    if len(pos)!=1 or pos[0]<167 or q['paused'] or t[pos[0]]['status']!='running':
        raise ValueError('fresh approved L row must be in actual running order')
    prev=t[165:167]
    if tuple(s['spec']['id'] for s in prev)!=NAMES or any(s['status'] not in TERMINAL for s in prev):
        raise ValueError('old B + Medoid order never actually terminated')
    if any(s['status'] in ('running','queued') for s in t[:pos[0]]):
        raise ValueError('another earlier approved row is pending')
    # The original held MMD_GPU_LOCK_FD inode, an independent acquire probe,
    # PID-zero/no-population for each predecessor helper, and empty driver
    # compute apps are required by the fresh launcher, not by a success flag.
    if (release_audit.get('locked') is not True or release_audit.get('compute_apps')!=[] or
        release_audit.get('drained')!={x:True for x in NAMES}):
        raise ValueError('terminal ordering alone does not prove resource release')
    return t[pos[0]]
