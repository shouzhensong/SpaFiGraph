"""Stage I: isolated additive predicted-paratope prior; no label inputs."""
import torch
from torch import nn
from model.cdr_mil import CDRModel

def inference_view(data):
    # Explicit whitelist: only intra-chain graph and residue inputs. This clone
    # leaves the original batch and its supervision untouched for the loss.
    clean=data.clone()
    for et in list(clean.edge_types):
        if et[0]!=et[2]:del clean[et]
    for nt in clean.node_types:
        allowed={'x','pos','plm','batch','ptr','num_nodes','cdr_group'}
        for key in list(clean[nt].keys()):
            if key not in allowed:del clean[nt][key]
    for key in list(clean._global_store.keys()):del clean[key]
    return clean

class StageIR2(CDRModel):
    def forward(self,data,*args,**kwargs):
        return super().forward(inference_view(data),*args,**kwargs)

