"""HPR-DC prototype: C3 decoder last layer (upstream pin f005f50).
Idea: Zhao et al. CVPR24 HPR, official MIT source ZhaoJingjing713/HPR.
Local independent implementation; no external weights or training data.
"""
import torch
from torch import nn
from torchvision.ops import roi_align


class HPRDC(nn.Module):
    def __init__(self, base, d, queries, classes, *, spatial, inner=64):
        super().__init__()
        self.base = base
        self.d, self.queries, self.inner = d, queries, inner
        self.spatial = spatial
        self.gen = nn.Linear(d, 2 * d * inner)
        self.n1, self.n2, self.n3 = nn.LayerNorm(inner), nn.LayerNorm(d), nn.LayerNorm(d)
        self.proj = nn.Linear(49 * d, d)
        self.inject = nn.Linear(d, d, bias=False)
        self.aux_score = nn.Linear(d, classes)
        self.aux_box = nn.Linear(d, 4)
        nn.init.zeros_(self.inject.weight)
        nn.init.zeros_(self.aux_box.weight)
        nn.init.zeros_(self.aux_box.bias)
        nn.init.constant_(self.aux_score.bias, -4.59512)
        self.aux = None
        self.debug = False
        self.debug_regions = None

    def read_region(self, refs, values, shapes):
        # refs [B,Q,4] normalized cxcywh. Upstream value [B,nhead,d/nhead,H*W].
        # Use the same encoded maps as the native sparse attention.
        b, q, _ = refs.shape
        c, wh = refs.detach().float().split(2, dim=-1)
        lo, hi = (c - wh/2).clamp(0, 1), (c + wh/2).clamp(0, 1)
        area3 = (wh[..., 0] * wh[..., 1]).clamp(min=0) * shapes[0][0]*shapes[0][1]
        # Canonical 56x56 input pixels at first level (stride8) as in author config.
        lvl = torch.floor(torch.log2(torch.sqrt(area3)/7 + 1e-6)).clamp(0, len(values)-1)
        ids = torch.arange(b, device=refs.device)[:, None].expand(b,q).reshape(-1)
        out = refs.new_zeros(b*q, 49, self.d, dtype=torch.float32)
        with torch.autocast(refs.device.type, enabled=False):
            for l, (v, (h, w)) in enumerate(zip(values, shapes)):
                hit = (lvl.reshape(-1)==l).nonzero().flatten()
                if not hit.numel():
                    continue
                scale = lo.new_tensor([w,h,w,h])
                # aligned=True is pinned for both arms, same continuous endpoint coordinates.
                boxes = torch.cat([lo,hi], -1).reshape(-1,4)[hit]*scale
                rois = torch.cat([ids[hit,None].float(), boxes], dim=1)
                feat = v.reshape(b,self.d,h,w).float().contiguous()
                rep = roi_align(feat, rois, (7,7), spatial_scale=1.0, sampling_ratio=2, aligned=True)
                out = out.index_copy(0, hit, rep.flatten(2).transpose(1,2))
        return out

    def dynamic(self, q, r):
        b,t,d = q.shape
        params = self.gen(q.reshape(-1,self.d))
        k,u = params.split(self.d*self.inner, dim=-1)
        h = self.n1(torch.bmm(r.to(k.dtype),k.reshape(-1,d,self.inner))).relu()
        h = self.n2(torch.bmm(h,u.reshape(-1,self.inner,d))).relu()
        return self.n3(self.proj(h.flatten(1))).relu().reshape(b,t,d)

    def forward(self, target, reference_points, value, spatial_shapes,
                attn_mask=None, query_pos_embed=None):
        out = self.base(target, reference_points, value, spatial_shapes, attn_mask, query_pos_embed)
        dn = out.shape[1] - self.queries
        if dn < 0 or reference_points.shape[-2:] != (1,4):
            raise ValueError("unexpected native DEIMv2 query/reference contract")
        ref = reference_points[:,dn:,0,:]
        if self.debug:
            # Seed gradient leaves on the real maps feeding ROIAlign, not fake regions.
            # This flag is OFF in both formal arms; the frozen encoder remains frozen.
            value = tuple(v.detach().requires_grad_(True) for v in value)
            self.debug_maps = value
        r = self.read_region(ref, value, spatial_shapes)
        if self.debug:
            r.retain_grad()
            self.debug_regions = r
        if not self.spatial:
            r = r.mean(dim=1, keepdim=True).expand_as(r)
        h = self.dynamic(out[:,dn:,:],r)
        # Preserve the native layout seen by existing classifier/FDR heads.
        refined = out.clone(memory_format=torch.preserve_format)
        refined[:,dn:,:].add_(self.inject(h).to(out.dtype))
        self.aux = None
        if self.training:
            p = ref.float().clamp(1e-6,1.-1e-6)
            self.aux = dict(pred_logits=self.aux_score(h),
                            pred_boxes=(torch.logit(p)+self.aux_box(h).float()).sigmoid())
        return refined

def install(detector, *, spatial):
    detector.requires_grad_(False)
    tr = detector.decoder
    dec = tr.decoder
    if dec.eval_idx != len(dec.layers)-1:
        raise ValueError("requires last effective eval layer also be last train layer")
    j = dec.eval_idx
    block = HPRDC(dec.layers[j], tr.hidden_dim, tr.num_queries, tr.num_classes, spatial=spatial)
    dec.layers[j] = block
    return block

def train_mode(detector, block):
    """Keep frozen BN buffers fixed; leave native decoder training+DN path active."""
    detector.train()
    detector.backbone.eval()
    detector.encoder.eval()
    block.train()

def forward_loss(detector, block, criterion, images, targets, *, epoch=0):
    out = detector(images, targets)
    main = criterion(out,targets,epoch=epoch)
    aux, block.aux = block.aux, None
    with torch.autocast(images.device.type,enabled=False):
        aux = {k:v.float() for k,v in aux.items()}
        ids = criterion.matcher(aux,targets,epoch=epoch)['indices']
        n = max(1,sum(len(t["labels"]) for t in targets))
        for loss in ('mal','boxes'):
            meta = criterion.get_loss_meta_info(loss,aux,targets,ids)
            for k, v in criterion.get_loss(loss,aux,targets,ids,n,**meta).items():
                if k in criterion.weight_dict:
                    main["roi_"+k] = .5*criterion.weight_dict[k]*v
    return out, main, aux

def patch_state(block):
    return {k:v for k,v in block.state_dict().items() if not k.startswith('base.')}

def deploy(detector, postprocessor):
    """The native PyTorch deploy path; saves identical postprocessor schema."""
    return detector.deploy().requires_grad_(False), postprocessor.deploy()

