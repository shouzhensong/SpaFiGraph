"""V3 input shape adapters, preserving native parameter names."""
import torch
from torch import nn
from model.paratope_first import StageIR2

class SurfaceShapeR6(StageIR2):
 def __init__(self,cfg):
  super().__init__(cfg)
  with torch.random.fork_rng(devices=[]):
   self.surface_shape_ag=nn.Linear(7,105,bias=False);self.surface_shape_ab=nn.Linear(7,105,bias=False)
   nn.init.zeros_(self.surface_shape_ag.weight);nn.init.zeros_(self.surface_shape_ab.weight)
 def forward(self,data,*args,**kwargs):
  g=data.clone()
  for nt,adapter in [('ag_res',self.surface_shape_ag),('ab_res',self.surface_shape_ab)]:
   v=g[nt].surface_shape;assert v.ndim==2 and v.shape==(g[nt].x.shape[0],7) and torch.isfinite(v).all();g[nt].x=g[nt].x+adapter(v)
  return super().forward(g,*args,**kwargs)

