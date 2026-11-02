"""Explicit PDB/CDR annotation to V3 graphs; no contact labels enter features."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser
from torch_geometric.data import HeteroData

from data.raad import ResidueGraphBuilder
from data.shape import NAMES, describe
from v3.common import CONTACT_TYPE, read_csv, sha256, validate_graph, write_csv

CDRS = ('H1', 'H2', 'H3', 'L1', 'L2', 'L3')


def residue_key(row, prefix=''):
    return (row[prefix+'chain'], int(row[prefix+'residue_number']),
            row.get(prefix+'insertion_code', '').strip())


def key_of(residue):
    return (residue.parent.id, int(residue.id[1]), residue.id[2].strip())


def geometry(pos, raw_shape):
    # Exact native nearest-24 construction: center occupies one slot and is
    # excluded from messages later, so there are at most 23 nonself messages.
    n = len(pos)
    dist = torch.cdist(pos.float(), pos.float())
    dist.fill_diagonal_(-1.)
    kk = min(24, n)
    neighbors = dist.argsort(1)[:, :kk]
    distances = dist.gather(1, neighbors).clamp_min(0.)
    valid = distances <= 8.
    if kk < 24:
        neighbors = torch.cat([neighbors, torch.arange(n)[:, None].expand(n, 24-kk)], 1)
        distances = torch.cat([distances, torch.zeros(n, 24-kk)], 1)
        valid = torch.cat([valid, torch.zeros(n, 24-kk, dtype=torch.bool)], 1)
    sasa = torch.expm1(torch.as_tensor(raw_shape[:, 0])).clamp_min(0.)
    return dict(sf_neighbors=neighbors, sf_distances=distances,
                sf_valid=valid, sf_exposure=sasa/(sasa+1.))


def build_record(row, base):
    def path(name):
        p = Path(row[name])
        return p if p.is_absolute() else base/p
    model = next(PDBParser(QUIET=True).get_structure(row['complex_id'], path('pdb')).get_models())
    ag_chains = set(row['antigen_chains'].split(';'))
    ab_chains = set(row['antibody_chains'].split(';'))
    if not ag_chains or not ab_chains or ag_chains & ab_chains:
        raise ValueError('Antigen and antibody chain lists must be nonempty and disjoint')
    if not (ag_chains | ab_chains) <= {c.id for c in model}:
        raise ValueError('Requested PDB chain is missing')
    annotation_rows = read_csv(path('cdr_csv'))
    annotation = {residue_key(r): CDRS.index(r['cdr_group']) for r in annotation_rows}
    if len(annotation) != len(annotation_rows):
        raise ValueError('Duplicate CDR residue annotation')
    graph = HeteroData(complex_id=row['complex_id'])
    metadata = {}
    raw_shapes = {}
    for side, chains in [('ag', ag_chains), ('ab', ab_chains)]:
        residues = [r for c in model if c.id in chains for r in c
                    if r.id[0] == ' ' and 'CA' in r and
                    (side == 'ag' or key_of(r) in annotation)]
        if not residues:
            raise ValueError('No observed residues selected for ' + side)
        if side == 'ab' and {key_of(r) for r in residues} != set(annotation):
            raise ValueError('CDR annotations must map exactly to observed antibody residues with CA')
        infos = [dict(resname=r.resname, chain_id=r.parent.id, res_id=int(r.id[1]),
                      ca_coord=r['CA'].coord, residue_obj=r) for r in residues]
        builder = ResidueGraphBuilder(k_nn=10, spatial_cutoff=8.0)
        node = graph[side+'_res']
        node.x = builder.compute_residue_features(infos)
        edges, node.pos, features = builder.build_multi_relational_graph(infos)
        shape = describe(model, chains)
        raw_shapes[side] = np.stack([shape[(r.parent.id, int(r.id[1]), r.id[2].strip(), r.resname)] for r in residues])
        # PLMs are disabled in the released V3 config. Do not synthesize PLM features.
        if side == 'ab':
            node.cdr_group = torch.tensor([annotation[key_of(r)] for r in residues])
        for rel in range(4):
            ee = edges[rel]
            store = graph[side+'_res', 'r'+str(rel), side+'_res']
            store.edge_index = torch.tensor(ee, dtype=torch.long).T.contiguous() if ee else torch.empty(2, 0, dtype=torch.long)
            store.edge_attr = torch.stack([features[(a, b, rel)] for a, b in ee]) if ee else torch.empty(0, 100)
        metadata[side] = [dict(chain=r.parent.id, residue_number=int(r.id[1]),
                              insertion_code=r.id[2].strip(), residue_name=r.resname) for r in residues]
    for key, value in geometry(graph['ag_res'].pos, raw_shapes['ag']).items():
        graph['ag_res'][key] = value
    indices = {s: {residue_key(r): i for i, r in enumerate(metadata[s])} for s in ['ag', 'ab']}
    if row.get('contacts_csv'):
        contacts = read_csv(path('contacts_csv'))
        pairs = sorted({(indices['ab'][residue_key(r, 'ab_')], indices['ag'][residue_key(r, 'ag_')]) for r in contacts})
        # Preserve native AsEP storage [Ab,Ag] despite declared Ag->Ab type.
        graph[CONTACT_TYPE].edge_index = torch.tensor(pairs, dtype=torch.long).T.contiguous() if pairs else torch.empty(2, 0, dtype=torch.long)
        for side, axis in [('ag', 1), ('ab', 0)]:
            y = torch.zeros(len(metadata[side]))
            if pairs:
                y[torch.tensor([p[axis] for p in pairs])] = 1
            graph[side+'_res'].y = y
    if row.get('labels_csv'):
        label_rows = read_csv(path('labels_csv'))
        labels = {(r['side'], residue_key(r)): int(r['label']) for r in label_rows}
        expected = {(s, k) for s in ['ag', 'ab'] for k in indices[s]}
        if len(labels) != len(label_rows) or set(labels) != expected or not set(labels.values()) <= {0, 1}:
            raise ValueError('Labels must cover every selected Ag and Ab residue exactly once')
        for side in ['ag', 'ab']:
            graph[side+'_res'].y = torch.tensor([labels[(side, residue_key(r))] for r in metadata[side]], dtype=torch.float32)
    return graph, raw_shapes, metadata, sha256(path('pdb'))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output-dir', required=True)
    norm = p.add_mutually_exclusive_group(required=True)
    norm.add_argument('--fit-normalization', action='store_true')
    norm.add_argument('--normalization')
    args = p.parse_args(argv)
    manifest = Path(args.manifest).resolve()
    output = Path(args.output_dir).resolve()
    # Refuse output reuse so accidentally overwriting frozen inputs is impossible.
    output.mkdir(parents=True, exist_ok=False)
    rows = read_csv(manifest)
    if len({r['complex_id'] for r in rows}) != len(rows):
        raise ValueError('complex_id must be unique')
    if any(r['split'] not in ['train', 'validation', 'test', 'predict'] for r in rows):
        raise ValueError('Unknown split')
    built = [(r, *build_record(r, manifest.parent)) for r in rows]
    if args.fit_normalization:
        train = [shapes for row, _, shapes, _, _ in built if row['split'] == 'train']
        if not train:
            raise ValueError('TRAIN rows required to fit normalization')
        stats = {}
        for side in ['ag', 'ab']:
            x = np.concatenate([s[side].astype(np.float64) for s in train])
            std = x.std(0)
            std[std < 1e-8] = 1.
            stats[side] = dict(mean=x.mean(0).tolist(), std=std.tolist(), train_nodes=len(x))
        normalization = dict(fit_split='train', feature_names=NAMES, stats=stats)
    else:
        normalization = json.loads(Path(args.normalization).read_text())
        if normalization['fit_split'] not in ['train', 'epitope_group_train'] or normalization.get('feature_names', NAMES) != NAMES:
            raise ValueError('TRAIN-fitted native feature normalization required')
    (output/'normalization.json').write_text(json.dumps(normalization, indent=2)+'\n')
    (output/'graphs').mkdir()
    out_rows = []
    for row, graph, shapes, metadata, pdb_hash in built:
        cid = row['complex_id']
        if not cid or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in cid):
            raise ValueError('complex_id must contain letters, numbers, underscore or hyphen')
        for side in ['ag', 'ab']:
            s = normalization['stats'][side]
            graph[side+'_res'].surface_shape = torch.tensor((shapes[side]-np.array(s['mean']))/np.array(s['std']), dtype=torch.float32)
        validate_graph(graph)
        path = output/'graphs'/(cid+'.pt')
        if path.exists():
            raise FileExistsError(path)
        torch.save(graph, path)
        (output/'graphs'/(cid+'.json')).write_text(json.dumps(metadata, indent=2)+'\n')
        out_rows.append(dict(complex_id=cid, split=row['split'], graph_path='graphs/'+cid+'.pt', sha256=sha256(path), pdb_sha256=pdb_hash))
    write_csv(output/'manifest.csv', out_rows)
    print(json.dumps(dict(status='PASS', graphs=len(out_rows), manifest=str(output/'manifest.csv'))))


if __name__ == '__main__':
    main()
