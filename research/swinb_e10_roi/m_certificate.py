"""M depends on actual B U weights plus a reviewed heldout result, not boolean claims."""
import json
from pathlib import Path
from bridge import E10_SHA,require,digest
from historical import pinned

B_SCOPE='REVIEWED_B_U_HELDOUT_OPPORTUNITY_FOR_M'
M_MENU='Swin-B_E10_Q32_ATSS_RPN'
POOL_NAMES={'P2E2','P13E2'}

def load(p,h):
    return json.loads(pinned(p,h).read_bytes())

class BCertificate:
    def __init__(self,cert,sha,bank,score):
        z=self.binding=load(cert,sha)
        require(z['scope']==B_SCOPE and z['parent_sha256']==E10_SHA and z['menu']==M_MENU and
            z['decision'].get('why') in ('actually_new_mixed_proposals','foreground_background_confusion'),
            'independent human reviewed B opportunity; no auto-promotion from mAP alone')
        root=Path(bank)
        fit=load(root/'fit-seal.json',z['fit_sha256'])
        seal=load(root/'sealed-h600.json',z['bank_sha256'])
        t=load(z['native_gpu_terminal'],z['gpu_terminal_sha256'])
        v=load(Path(score)/'complete.json',z['score_sha256'])
        require(fit['outcome']=='FROZEN_E10_TWO_NATIVE_ROI_CLONES_COMPLETE' and fit['updates_per_arm']==1400 and
            seal['scope']=='B_HYBRID' and seal['endpoint']==E10_SHA and seal['images']==600 and
            seal['fit_seal_sha256']==z['fit_sha256'] and seal['h600_labels_read'] is False and
            len(seal['sha256_by_stem'])==600 and seal['test1000'] is False and
            t['outcome']=='COMPLETE' and t['native_status']==0 and t['safe_release'] is True and
            t['gpu_bank_sha256']==z['bank_sha256'] and t['service']['MainPID']==t['service']['ControlPID']=='0' and
            t['service']['ActiveState']=='inactive', 'real independent completed-and-released B GPU and heldout frames')
        require(v['stage']=='S0' and v['scope']=='same_B_x2_only' and v['menu']==M_MENU and
            v['held_out_images']==600 and v['parent_sha256']==E10_SHA and
            v['fit_sha256']==z['fit_sha256'] and v['bank_sha256']==z['bank_sha256'] and
            v['gpu_terminal_sha256']==z['gpu_terminal_sha256'] and v['gt_read_after_candidates_sealed'] is True and
            v['test1000'] is False and set(v['pool_report'])==POOL_NAMES and
            set(v['independent_native'])=={'Q32','R_RPN','R_Mix','U_Mix'}, 'actual B two-pool + native heldout receipt')
        u=fit['independent_u']
        require(u['name']=='U-final-raw.pth' and u['arm']=='U' and u['updates']==1400 and
            u['parent_sha256']==E10_SHA and u['sha256']==v['U_sha256']==z['u_sha256'] and
            (root/u['name']).stat().st_size==u['bytes'],'exact independent U-final raw state, not R or pair optimizer')
        self.weight=pinned(root/u['name'],z['u_sha256'])
        self.stems=frozenset(seal['sha256_by_stem']);self.sha=sha
        # A concrete scored comparison pinned in the later independent M review.
        # Absence of this evidence cannot turn into an implicit tuning or threshold change.
        a=z['decision']
        if a['why']=='actually_new_mixed_proposals':
            require(a['pool'] in POOL_NAMES and a['comparison']=='paired_independent_geometry' and
                a['threshold_slot'] in range(10) and a['witness_positive_count']>0 and
                v['pool_report'][a['pool']][a['comparison']]['new'][a['threshold_slot']]==a['witness_positive_count'],
                'review points to a real official B matched new-target count')
        else:
            # Different rationale requires an existing signed confusion audit, not inferred from mAP.
            h=load(a['already_scored_separate_audit'],a['separate_audit_sha256'])
            require(h['scope']=='B_U_HELDOUT_FOREGROUND_BACKGROUND_AUDIT' and
                h['u_sha256']==z['u_sha256'] and h['matched_score_sha256']==z['score_sha256']
                and h['background_or_false_negative_witnesses']>=a['witness_positive_count']>0,
                'no actual evidence for foreground/background follow-up')

    def authenticate_head(self,u):
        import torch
        x=torch.load(pinned(self.weight,self.binding['u_sha256']),map_location='cpu',weights_only=True,mmap=True)
        r=u.state_dict()
        require(set(x)==set(r) and all(v.dtype==r[k].dtype and torch.equal(v,r[k].detach().cpu()) for k,v in x.items())
            and not u.training and not any(q.requires_grad for q in u.parameters()),
            'M only compares original authenticated frozen RGB U model parameters')

def require_m_authority(path,pin,certificate,registered):
    q=load(path,pin)
    s=q['new_owner_approval']
    require(q['scope']=='ONE_FIXED_REGISTERED_M_SAME_U_PROPOSALS' and s.startswith('Sentinel_') and len(s)==41
          and q['b_certificate_sha256']==certificate.sha and q['u_sha256']==certificate.binding['u_sha256']
          and q['registration_manifest_sha256']==registered.sha and q['registration_audit_sha256']==registered.audit_sha and
          certificate.stems.issubset(registered.rows) and q['run_frozen_dose']==1400 and q['test1000'] is False,
          'M has neither approved real B predecessor nor registration proof without future independently pinned release')
    return q
