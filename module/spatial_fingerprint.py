"""Fingerprint parent and hook order, preserving native implementation."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from model.surface_shape import SurfaceShapeR6

class SpatialFingerprintAttention(nn.Module):
    def __init__(self, dim=128, fp=32, heads=2):
        super().__init__()
        assert fp % heads == 0
        self.fp, self.heads = fp, heads
        with torch.random.fork_rng(devices=[]):
            def projector():
                return nn.Sequential(nn.Linear(dim+7, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, fp))
            self.ag_fp, self.ab_fp = projector(), projector()
            self.query = nn.Linear(dim+2*fp, fp, bias=False)
            self.key = nn.Linear(dim+2*fp, fp, bias=False)
            self.gate = nn.Linear(dim+2*fp, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.constant_(self.gate.bias, math.log((.02/.3)/(1-.02/.3)))
            self.fp_gain_raw = nn.Parameter(torch.tensor(math.log((.02/.5)/(1-.02/.5))))
        self.enabled = True

    def forward(self, z, ag, ab, ag_shape, ab_shape, neighbors, distances, valid, exposure):
        a = F.normalize(self.ag_fp(torch.cat([ag, ag_shape], -1)), dim=-1)
        b = F.normalize(self.ab_fp(torch.cat([ab, ab_shape], -1)), dim=-1)
        similarity = a @ b.T / .2
        partner_context = similarity.softmax(-1) @ b
        h = torch.cat([ag, a, partner_context], -1)
        n, k = neighbors.shape
        dh = self.fp // self.heads
        q = self.query(h).view(n, self.heads, dh)
        keys = self.key(h).view(n, self.heads, dh)[neighbors]
        score = (q[:, None] * keys).sum(-1) / math.sqrt(dh)
        score = score - .5*(distances[..., None]/4.)**2
        # Exposure is computed on the isolated antigen. Self is always a valid fallback.
        access = (exposure[:, None]*exposure[neighbors]).clamp_min(.01)
        score = score + access.log()[..., None]
        score = score.masked_fill(~valid[..., None], -torch.inf)
        alpha = score.softmax(1).mean(-1)
        pair = z + .5*torch.sigmoid(self.fp_gain_raw)*similarity
        local_pair = (alpha[..., None]*pair[neighbors]).sum(1)
        gate = .3*torch.sigmoid(self.gate(h))
        result = (1-gate)*pair + gate*local_pair
        if not self.enabled:
            result = z
        return result, dict(fp_similarity=similarity, neighbors=neighbors, valid=valid,
                            attention=alpha, region_gate=gate, fp_gain=.5*torch.sigmoid(self.fp_gain_raw))


class SpatialFingerprintV2(SurfaceShapeR6):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.spatial_fingerprint = SpatialFingerprintAttention(int(cfg.model.epiformer.residue_dim))

    def forward(self, data, *args, **kwargs):
        # Closure includes input features and isolated-antigen geometry ONLY, never y/contact edges.
        graphs = []
        for i in range(int(data['ag_res'].batch.max())+1):
            ma, mb = data['ag_res'].batch == i, data['ab_res'].batch == i
            if bool(ma.any()) and bool(mb.any()):
                graphs.append((data['ag_res'].surface_shape[ma], data['ab_res'].surface_shape[mb],
                    data['ag_res'].sf_neighbors[ma], data['ag_res'].sf_distances[ma],
                    data['ag_res'].sf_valid[ma], data['ag_res'].sf_exposure[ma]))
        count, features = [0], []
        def refine(module, inputs, output):
            i = count[0]; count[0] += 1
            result, aux = self.spatial_fingerprint(output['interaction_matrix'].squeeze(0),
                output['ag_embed'], output['ab_embed'], *graphs[i])
            features.append(aux)
            raw = result.unsqueeze(0)
            epi, para = module._compute_residue_probabilities(raw if module.sampling_strat=='top_k_lse' else raw.sigmoid())
            return {**output, 'interaction_matrix': raw, 'epitope_prob': epi.squeeze(0), 'paratope_prob': para.squeeze(0)}
        # Registered before CDRModel's aggregation hook, so unchanged CDR-MIL pools refined logits.
        handle = self.decoder.register_forward_hook(refine)
        try:
            result = super().forward(data, *args, **kwargs)
            assert count[0] == len(graphs)
            return {**result, 'spatial_fingerprint_aux': features}
        finally:
            handle.remove()

