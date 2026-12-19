"""Proposed fixed-seat L-E6 raw-box substitution. Interface test only, not approved scoring."""
from collections import Counter
from dataclasses import replace

from stage_trace import one_member_tuple


def patch_fixed_seats(native_members, full, full_native_after_l70, l_slot, valid_box):
    """Return FULL S0 in original order, changing only eligible box coordinates.

    All indices refer to the identity-bearing original traces. The GT and the
    detection scorer are not inputs. The caller must first exact-check full
    against the sealed FULL output and provide its actual paired native trace.
    NMS, rank, score and seats are inherited from FULL, not replayed here.
    """
    native_groups=Counter(key for row in native_members
                          if (key:=one_member_tuple(row)) is not None)
    full_groups=Counter(key for row in full['m']
                        if (key:=one_member_tuple(row)) is not None)
    leaf=dict(full_native_after_l70)
    if len(leaf)!=len(full_native_after_l70):
        raise ValueError('duplicate L native flat identity')
    if len(full['pool_owners'])!=len(full['credit']):
        raise ValueError('FULL pool linkage length changed')
    post_credit={id(row):i for i,row in enumerate(full['credit'])}
    if len(post_credit)!=len(full['credit']):
        raise ValueError('lost credit object identity')
    result=[]; ledger=Counter(); used=set()
    for seat in full['final']:
        if id(seat) not in post_credit:
            raise ValueError('unbound FULL final seat')
        owner=full['pool_owners'][post_credit[id(seat)]]
        if owner<0:
            ledger['not_wbf']+=1;result.append(seat);continue
        key=one_member_tuple(full['m'][owner])
        if key is None or len(set(key))!=len(key) or native_groups[key]!=1 or full_groups[key]!=1:
            ledger['ambiguous_or_changed_cluster']+=1;result.append(seat);continue
        only_l=[flat for stream,flat in key if stream==l_slot]
        if len(key)<2 or len(only_l)!=1:
            ledger['not_one_L_in_multi_member_cluster']+=1;result.append(seat);continue
        flat=only_l[0]
        if flat in used or flat not in leaf or flat%12!=seat.category or leaf[flat].category!=seat.category:
            raise ValueError('unbound, duplicated, or class-inconsistent L flat')
        used.add(flat)
        updated=replace(seat,xywh=leaf[flat].xywh)
        if not valid_box(updated) or updated.confidence!=seat.confidence or updated.category!=seat.category:
            raise ValueError('changed seat semantics or invalid existing native coordinates')
        ledger['eligible']+=1
        if updated.xywh!=seat.xywh:
            ledger['coordinates_changed']+=1;result.append(updated)
        else:result.append(seat)
    if len(result)!=len(full['final']):raise ValueError('capacity changed')
    return result,ledger
