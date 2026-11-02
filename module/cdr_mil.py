"""Opt-in CDR hierarchical MIL. No encoder, affinity or legacy decoder changes."""
import math
import torch
from torch import nn
from model.epiformer import EpiformerModel

CDRS=('H1','H2','H3','L1','L2','L3')

def top_lme(z,k=2,tau=.5):
    k=min(k,z.shape[-1])
    if k<1: raise ValueError('Empty MIL bag')
    return tau*(torch.logsumexp(torch.topk(z,k,dim=-1).values/tau,dim=-1)-math.log(k))

class CDRHierarchicalMIL(nn.Module):
    def __init__(self,dim=128):
        super().__init__()
        # Preserve the caller's RNG, including the subsequent fold model init.
        with torch.random.fork_rng(devices=[]):
            self.weight_net=nn.Sequential(nn.Linear(2*dim,16),nn.SiLU(),nn.Linear(16,1))
        self.group_bias=nn.Parameter(torch.zeros(6))
        self.gamma=nn.Parameter(torch.zeros(()))
        self.last_diagnostics={}

    def forward(self,z,ag,ab,groups):
        if z.ndim!=2 or z.shape!=(len(ag),len(ab)) or groups.shape!=(len(ab),):
            raise ValueError('CDR MIL axis/shape mismatch')
        if torch.any((groups<0)|(groups>5)): raise ValueError('Invalid CDR group')
        scores=[];weights=[];present=[]
        for c in range(6):
            mask=groups==c
            if not bool(mask.any()): continue
            scores.append(top_lme(z[:,mask]))
            ctx=ab[mask].mean(0).expand(len(ag),-1)
            weights.append(self.weight_net(torch.cat((ag,ctx),dim=-1)).squeeze(-1)+self.group_bias[c])
            present.append(c)
        if not present: raise ValueError('No observed CDR residues')
        w=torch.softmax(torch.stack(weights,-1),-1)
        group_logit=(w*torch.stack(scores,-1)).sum(-1)
        base=top_lme(z)
        strength=torch.tanh(self.gamma)
        result=torch.sigmoid(base+strength*(group_logit-base))
        with torch.no_grad():
            diagnostics={'gamma':float(self.gamma),'strength':float(strength),
                         'entropy':float(-(w*w.clamp_min(1e-12).log()).sum(-1).mean()),
                         'mean_abs_logit_correction':float((strength*(group_logit-base)).abs().mean())}
            for c in range(6):
                diagnostics['weight_'+CDRS[c]]=float(w[:,present.index(c)].mean()) if c in present else 0.
            self.last_diagnostics=diagnostics
        return result

class CDRModel(EpiformerModel):
    def __init__(self,cfg):
        super().__init__(cfg)
        self.cdr_mil=CDRHierarchicalMIL(cfg.model.epiformer.residue_dim)

    def forward(self,data,*args,**kwargs):
        # Scoped hook preserves the original per-graph forward and removes itself
        # even on failure. This path has no gradient checkpointing or VAT.
        groups=[]
        for graph in range(int(data['ag_res'].batch.max())+1):
            if bool((data['ag_res'].batch==graph).any()) and bool((data['ab_res'].batch==graph).any()):
                groups.append(data['ab_res'].cdr_group[data['ab_res'].batch==graph])
        calls=[0]
        def aggregate(module,inputs,output):
            i=calls[0];calls[0]+=1
            output=dict(output)
            output['epitope_prob']=self.cdr_mil(output['interaction_matrix'].squeeze(0),output['ag_embed'],output['ab_embed'],groups[i])
            return output
        handle=self.decoder.register_forward_hook(aggregate)
        try:
            result=super().forward(data,*args,**kwargs)
            if calls[0]!=len(groups): raise RuntimeError('Decoder/CDR graph count mismatch')
            return result
        finally: handle.remove()
