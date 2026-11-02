"""Isolated-partner shape descriptors; frozen feature definitions."""
import copy
import numpy as np
from scipy.spatial import cKDTree
from Bio.PDB.SASA import ShrakeRupley

NAMES = ["log1p_sasa_A2", "log1p_CA_neighbors8A", "log1p_CA_neighbors12A", "curvature", "linearity", "planarity", "shape_valid"]

def key(r):return (r.parent.id,int(r.id[1]),r.id[2].strip(),r.resname)


def describe(original,chains):
 m=copy.deepcopy(original)
 for c in list(m):
  if c.id not in chains:m.detach_child(c.id);continue
  for r in list(c):
   if r.id[0]!=' ':c.detach_child(r.id);continue
   for a in list(r):
    if a.element in ('H','D'):r.detach_child(a.id)
   if not len(r):c.detach_child(r.id)
 sr=ShrakeRupley(probe_radius=1.4,n_points=100);sr.compute(m,level='R');rs=[r for c in m for r in c if 'CA' in r];pos=np.array([r['CA'].coord for r in rs],dtype=np.float64);assert len(rs)>0;tree=cKDTree(pos);out={}
 for i,r in enumerate(rs):
  n8=tree.query_ball_point(pos[i],8.);n12=tree.query_ball_point(pos[i],12.);valid=False;curv=linear=planar=0.
  if len(n8)>=4:
   q=pos[n8];q=q-q.mean(0);e=np.maximum(np.linalg.eigvalsh(q.T@q/len(q)),0.)
   if e.sum()>1e-12 and e[-1]>1e-12:valid=True;curv=e[0]/e.sum();linear=(e[2]-e[1])/e[2];planar=(e[1]-e[0])/e[2]
  v=np.array([np.log1p(r.sasa),np.log1p(len(n8)-1),np.log1p(len(n12)-1),curv,linear,planar,float(valid)],dtype=np.float32);assert np.isfinite(v).all();out[key(r)]=v
 return out

