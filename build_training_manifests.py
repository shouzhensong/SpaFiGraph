"""Freeze ordinary batches plus group-balanced differential pair draws."""
import argparse
import collections
import hashlib
import json
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.utils.data import DataLoader
from v3.common import read_csv, sha256, write_csv


def stage_seed(seed, epoch, step, tag):
    return int.from_bytes(hashlib.sha256(f'K5A|{seed}|{epoch}|{step}|{tag}'.encode()).digest()[:8], 'little')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--pair-bank', required=True)
    ap.add_argument('--output-dir', required=True)
    ap.add_argument('--seeds', type=int, nargs='+', default=[42,123,456])
    ap.add_argument('--epochs', type=int, default=130)
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=False)
    ids = [r['complex_id'] for r in read_csv(args.manifest) if r['split'] == 'train']
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError('Unique TRAIN graph IDs required')
    groups = collections.defaultdict(list)
    for row in read_csv(args.pair_bank):
        if row['complex_a'] not in ids or row['complex_b'] not in ids:
            raise ValueError('Pair bank must contain TRAIN complexes only')
        groups[row['antigen_hash']].append(row)
    if not groups:
        raise ValueError('Empty TRAIN pair bank')
    group_ids = sorted(groups)
    for seed in args.seeds:
        loader = DataLoader(list(range(len(ids))),batch_size=args.batch_size,shuffle=True,
                            generator=torch.Generator().manual_seed(seed),drop_last=False,num_workers=0)
        rows = []
        for epoch in range(1,args.epochs+1):
            for step,indices in enumerate(loader,1):
                group = random.Random(stage_seed(seed,epoch,step,'group')).choice(group_ids)
                pair = random.Random(stage_seed(seed,epoch,step,'pair_K5A-0')).choice(groups[group])
                rows.append(dict(epoch=epoch,step=step,normal_complex_ids=json.dumps([ids[i] for i in indices.tolist()]),
                                 aux_complex_a=pair['complex_a'],aux_complex_b=pair['complex_b']))
        write_csv(out/f'batch_manifest_seed{seed}.csv',rows)
    (out/'provenance.json').write_text(json.dumps(dict(graph_manifest_sha256=sha256(args.manifest),
        pair_bank_sha256=sha256(args.pair_bank),seeds=args.seeds,epochs=args.epochs,batch_size=args.batch_size,
        auxiliary_sampling='uniform antigen group then uniform informative pair',
        historical_replay='requires original ordered IDs, pair bank and frozen manifest; regeneration alone does not establish exact replay',
        test_access=False),indent=2)+'\n')


if __name__ == '__main__':
    main()
