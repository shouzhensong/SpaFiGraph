"""Complete V3 entry point. Native classes with portable imports only."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model.spatial_fingerprint import SpatialFingerprintV2

class RegionFeatureAttention(nn.Module):
    def __init__(self, dim=128, fp=32, heads=2):
        super().__init__()
        assert fp % heads == 0
        self.fp, self.heads = fp, heads
        with torch.random.fork_rng(devices=[]):
            def projector():
                return nn.Sequential(nn.Linear(dim+7,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,fp))
            # Same projector construction order and distribution as V2.
            self.ag_fp,self.ab_fp=projector(),projector()
            width=dim+2*fp
            self.norm=nn.LayerNorm(width)
            self.query=nn.Linear(width,fp,bias=False)
            self.key=nn.Linear(width,fp,bias=False)
            self.value=nn.Linear(width,fp,bias=False)
            self.output=nn.Linear(fp,fp,bias=False)
            self.gate=nn.Linear(width,1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias,math.log((.1/.3)/(1-.1/.3)))
            self.fp_gain_raw=nn.Parameter(torch.tensor(math.log((.02/.5)/(1-.02/.5))))
        self.enabled=True

    def forward(self,z,ag,ab,ag_shape,ab_shape,neighbors,distances,valid,exposure):
        a=F.normalize(self.ag_fp(torch.cat([ag,ag_shape],-1)),dim=-1)
        b=F.normalize(self.ab_fp(torch.cat([ab,ab_shape],-1)),dim=-1)
        similarity=a@b.T/.2
        partner_context=similarity.softmax(-1)@b
        h=self.norm(torch.cat([ag,a,partner_context],-1))
        n,k=neighbors.shape;dh=self.fp//self.heads
        q=F.normalize(self.query(h).view(n,self.heads,dh),dim=-1)
        keys=F.normalize(self.key(h).view(n,self.heads,dh),dim=-1)[neighbors]
        score=2.*(q[:,None]*keys).sum(-1)-.5*(distances[...,None]/4.)**2
        # Key accessibility is the part that actually survives row normalization.
        score=score+exposure[neighbors].clamp_min(.01).log()[...,None]
        nonself=valid&(neighbors!=torch.arange(n,device=z.device)[:,None])
        score=score.masked_fill(~nonself[...,None],-torch.inf)
        has_neighbors=nonself.any(1)
        score=torch.where(has_neighbors[:,None,None],score,torch.zeros_like(score))
        alpha=score.softmax(1)*nonself[...,None]
        values=self.value(h).view(n,self.heads,dh)
        # Distinct heads carry distinct value channels. The native residual supplies self evidence.
        delta=(alpha[...,None]*(values[neighbors]-values[:,None])).sum(1).reshape(n,self.fp)
        feature_update=self.output(delta)
        # Antibody-specific signed residual, bounded to protect the native pair evidence.
        correction=2.*torch.tanh(feature_update@b.T)
        gate=.3*torch.sigmoid(self.gate(h))*has_neighbors[:,None]
        fp_gain=.5*torch.sigmoid(self.fp_gain_raw)
        result=z+fp_gain*similarity+gate*correction
        if not self.enabled:result=z
        return result,dict(fp_similarity=similarity,neighbors=neighbors,valid=valid,
            attention=alpha.mean(-1),attention_heads=alpha,region_gate=gate,fp_gain=fp_gain,
            region_correction=gate*correction,has_neighbors=has_neighbors)


class SpatialFingerprintV3(SpatialFingerprintV2):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.spatial_fingerprint=RegionFeatureAttention(int(cfg.model.epiformer.residue_dim))

