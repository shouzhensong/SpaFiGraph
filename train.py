"""Train the complete V3 using explicit TRAIN/validation graph manifests."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from v3.common import ROOT, load_graphs, make_model, read_csv, seed_all, sha256, write_csv
from v3.objective import differential, objective


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--config', default=str(ROOT/'configs/v3_ratio.yaml'))
    p.add_argument('--output-dir', required=True)
    p.add_argument('--normalization', required=True, help='TRAIN-fitted normalization used for the prepared graphs')
    p.add_argument('--device', default='cpu', help='cpu or an explicitly authorized logical cuda:N')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--pair-bank', help='Curated TRAIN-only aligned differential pairs')
    p.add_argument('--batch-manifest', help='Frozen epoch/step/main IDs and designated auxiliary pair')
    p.add_argument('--main-only', action='store_true', help='Explicit alternative recipe without differential loss')
    p.add_argument('--threads', type=int, default=3)
    args = p.parse_args(argv)
    if args.main_only:
        if args.pair_bank or args.batch_manifest:
            p.error('--main-only cannot be combined with differential manifests')
    elif not (args.pair_bank and args.batch_manifest):
        p.error('Complete V3 training requires --pair-bank and --batch-manifest; use --main-only explicitly for a different recipe')
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    seed_all(args.seed)
    cfg = OmegaConf.load(args.config)
    cfg.seed = args.seed
    if args.epochs:
        cfg.training.epochs = args.epochs
    if args.batch_size:
        cfg.training.batch_size = args.batch_size
    OmegaConf.save(cfg, output/'config.yaml')
    normalization = json.loads(Path(args.normalization).read_text())
    if normalization['fit_split'] not in ['train', 'epitope_group_train']:
        raise ValueError('Normalization must be fitted on TRAIN only')
    prepared_normalization = json.loads((Path(args.manifest).resolve().parent/'normalization.json').read_text())
    if normalization['stats'] != prepared_normalization['stats']:
        raise ValueError('Supplied normalization disagrees with prepared graph normalization')
    (output/'normalization.json').write_text(json.dumps(normalization, indent=2)+'\n')
    train = load_graphs(args.manifest, {'train'}, require_labels=True)
    val = load_graphs(args.manifest, {'validation'}, require_labels=True)
    by_id = {g.complex_id: g for g in train}
    if set(by_id) & {g.complex_id for g in val}:
        raise ValueError('TRAIN/validation complex IDs overlap')
    batches = read_csv(args.batch_manifest) if args.batch_manifest else None
    bank = {(r['complex_a'], r['complex_b']): r for r in read_csv(args.pair_bank)} if args.pair_bank else {}
    if batches:
        for r in batches:
            ids = json.loads(r['normal_complex_ids'])
            key = (r.get('aux_complex_a', r.get('complex_a')), r.get('aux_complex_b', r.get('complex_b')))
            if not set(ids) <= set(by_id) or key not in bank or not set(key) <= set(by_id):
                raise ValueError('Batch/differential manifests must use TRAIN graphs only')
        for row in bank.values():
            for axis in ['a', 'b']:
                nodes = json.loads(row['nodes_'+axis])
                if not nodes or min(nodes) < 0 or max(nodes) >= len(by_id[row['complex_'+axis]]['ag_res'].x):
                    raise ValueError('Differential alignment lies outside a TRAIN graph')
            if len(json.loads(row['nodes_a'])) != len(json.loads(row['nodes_b'])) or len(json.loads(row['nodes_a'])) != len(json.loads(row['targets'])):
                raise ValueError('Differential alignment/target sizes disagree')
            ya = by_id[row['complex_a']]['ag_res'].y[json.loads(row['nodes_a'])]
            yb = by_id[row['complex_b']]['ag_res'].y[json.loads(row['nodes_b'])]
            if (ya-yb).tolist() != json.loads(row['targets']):
                raise ValueError('Differential targets disagree with TRAIN labels')
    model = make_model(cfg, native_initialization=cfg.training.initialization == 'native_second_construction').to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.hparams.train.learning_rate,
                                 weight_decay=cfg.hparams.train.weight_decay)
    sc = cfg.training.scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=sc.factor,
                                                          patience=sc.patience, min_lr=sc.min_lr)
    loader = DataLoader(train, batch_size=cfg.training.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed), num_workers=0)
    validation = DataLoader(val, batch_size=cfg.training.batch_size, shuffle=False, num_workers=0,
                            generator=torch.Generator().manual_seed(args.seed))
    best, stopping_best, stale = float('inf'), float('inf'), 0
    trajectory = []
    provenance = {'graph_manifest_sha256': sha256(args.manifest),
                  'normalization_sha256': sha256(args.normalization),
                  'pair_bank_sha256': sha256(args.pair_bank) if args.pair_bank else None,
                  'batch_manifest_sha256': sha256(args.batch_manifest) if args.batch_manifest else None,
                  'recipe': 'main_only_alternative' if args.main_only else 'main_plus_differential',
                  'test_access': False, 'seed': args.seed}
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    for epoch in range(1, cfg.training.epochs+1):
        started = time.perf_counter()
        model.train()
        losses = []
        if batches:
            selected = [r for r in batches if int(r['epoch']) == epoch]
            if not selected or [int(r['step']) for r in selected] != list(range(1, len(selected)+1)):
                raise ValueError('Frozen manifest needs consecutive steps for every requested epoch')
            exposed = [c for r in selected for c in json.loads(r['normal_complex_ids'])]
            if sorted(exposed) != sorted(by_id):
                raise ValueError('Every TRAIN graph must occur exactly once per main-task epoch')
            iterator = ((Batch.from_data_list([by_id[c] for c in json.loads(r['normal_complex_ids'])]), r) for r in selected)
        else:
            iterator = ((batch, None) for batch in loader)
        for step, (batch, row) in enumerate(iterator, 1):
            batch = batch.to(args.device)
            optimizer.zero_grad()
            out = model(batch)
            loss, _ = objective(model, out, batch, cfg, epoch)
            if row:
                key = (row.get('aux_complex_a', row.get('complex_a')), row.get('aux_complex_b', row.get('complex_b')))
                loss = loss+cfg.training.lambda_differential*differential(model, by_id, bank[key], args.seed, epoch, step)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.gradient_clip)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in validation:
                batch = batch.to(args.device)
                loss, _ = objective(model, model(batch), batch, cfg, epoch)
                val_losses.append(float(loss))
        value = float(np.mean(val_losses))
        if not np.isfinite(value):
            raise FloatingPointError('Non-finite validation loss')
        scheduler.step(value)
        # Native checkpoint saves every strict new minimum; min_delta applies
        # only to early stopping, not to best-checkpoint selection.
        improved = value < best
        if improved:
            best = value
        if value < stopping_best-cfg.training.min_delta:
            stopping_best, stale = value, 0
        else:
            stale += 1
        state = dict(model_state_dict=model.state_dict(), config=OmegaConf.to_container(cfg, resolve=True),
                     normalization=normalization, epoch=epoch, best_validation_loss=best,
                     seed=args.seed, provenance=provenance)
        torch.save(state, output/'last.pt')
        if improved:
            torch.save(state, output/'best.pt')
        trajectory.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), validation_loss=value,
                               learning_rate=optimizer.param_groups[0]['lr'], best=int(improved),
                               seconds=time.perf_counter()-started))
        write_csv(output/'trajectory.csv', trajectory)
        print(json.dumps(trajectory[-1]), flush=True)
        if stale >= cfg.training.patience:
            break
    (output/'status.json').write_text(json.dumps(dict(status='COMPLETE', best_validation_loss=best,
                                                      epochs=len(trajectory), **provenance), indent=2)+'\n')


if __name__ == '__main__':
    main()
