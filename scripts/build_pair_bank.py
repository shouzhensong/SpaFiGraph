"""Build TRAIN-only differential targets from explicitly curated alignments."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from v3.common import load_graphs, read_csv, write_csv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--alignments', required=True, help='CSV: antigen_hash,complex_a,complex_b,nodes_a,nodes_b; arrays are JSON')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    path = Path(args.output)
    if path.exists():
        raise FileExistsError(path)
    graphs = {g.complex_id:g for g in load_graphs(args.manifest, {'train'}, require_labels=True)}
    result, excluded, seen = [], [], set()
    for row in read_csv(args.alignments):
        a, b = row['complex_a'], row['complex_b']
        if a == b or a not in graphs or b not in graphs or not row['antigen_hash']:
            raise ValueError('Alignments must identify two distinct TRAIN complexes and a curated antigen group')
        if (a,b) in seen:
            raise ValueError('Duplicate pair')
        seen.add((a,b))
        na, nb = json.loads(row['nodes_a']), json.loads(row['nodes_b'])
        if not na or len(na) != len(nb) or len(set(na)) != len(na) or len(set(nb)) != len(nb):
            raise ValueError('Alignment must be nonempty, equal length and one-to-one')
        if any(not isinstance(n,int) or n < 0 or n >= len(graphs[a]['ag_res'].x) for n in na) or any(not isinstance(n,int) or n < 0 or n >= len(graphs[b]['ag_res'].x) for n in nb):
            raise ValueError('Aligned node index is outside the selected antigen')
        # The alignment itself must be curated externally; PDB numbering alone
        # is not treated as proof of matching antigen identity or correspondence.
        ya = graphs[a]['ag_res'].y[na]
        yb = graphs[b]['ag_res'].y[nb]
        target = (ya-yb).to(dtype=torch.int64).tolist()
        count = sum(t != 0 for t in target)
        if not count:
            excluded.append(dict(complex_a=a,complex_b=b,reason='No differential labels on the supplied alignment'))
            continue
        result.append(dict(antigen_hash=row['antigen_hash'],complex_a=a,complex_b=b,
                           nodes_a=json.dumps(na),nodes_b=json.dumps(nb),targets=json.dumps(target),n_retained_diff=count))
    if not result:
        raise ValueError('No informative TRAIN pair')
    write_csv(path,result)
    path.with_suffix('.audit.json').write_text(json.dumps(dict(pairs=len(result),excluded=excluded,
        test_access=False,alignment_source='explicit user-curated input'),indent=2)+'\n')


if __name__ == '__main__':
    main()
