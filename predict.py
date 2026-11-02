"""Export residue-level epitope/paratope predictions from a frozen V3 checkpoint."""
import argparse
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch
from v3.common import load_checkpoint, load_graphs, sha256, write_csv


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--config', help='Required for a native checkpoint without embedded portable config')
    p.add_argument('--split', choices=['train', 'validation', 'test', 'predict'], default='predict')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default='cpu')
    p.add_argument('--threads', type=int, default=3)
    p.add_argument('--save-pair-scores', action='store_true', help='Also save pair logits and fingerprint/region contributions')
    args = p.parse_args(argv)
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    cfg = OmegaConf.load(args.config) if args.config else None
    model, cfg = load_checkpoint(args.checkpoint, cfg, args.device)
    graphs = load_graphs(args.manifest, {args.split})
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    normalization = json.loads((Path(args.manifest).resolve().parent/'normalization.json').read_text())
    if 'normalization' in checkpoint and checkpoint['normalization']['stats'] != normalization['stats']:
        raise ValueError('Prepared graph normalization does not match checkpoint')
    model.eval()
    rows = []
    with torch.no_grad():
        for graph in graphs:
            cid = graph.complex_id
            metadata_path = Path(args.manifest).resolve().parent/'graphs'/(cid+'.json')
            metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
            batch = Batch.from_data_list([graph]).to(args.device)
            out = model(batch)
            for side, name in [('ag', 'epitope'), ('ab', 'paratope')]:
                probs = out[name+'_prob'].cpu().flatten().tolist()
                for i, prob in enumerate(probs):
                    residue = metadata.get(side, [{} for _ in probs])[i]
                    node = graph[side+'_res']
                    rows.append(dict(complex_id=cid, side=side, node_index=i,
                                     chain=residue.get('chain', ''), residue_number=residue.get('residue_number', ''),
                                     insertion_code=residue.get('insertion_code', ''), residue_name=residue.get('residue_name', ''),
                                     probability=prob, prediction=int(prob > float(cfg.threshold)),
                                     truth=int(node.y[i]) if 'y' in node else ''))
            if args.save_pair_scores:
                aux = out['spatial_fingerprint_aux'][0]
                saved = {k: v.cpu() for k, v in aux.items() if isinstance(v, torch.Tensor)}
                saved['pair_logits'] = out['interaction_matrix'].cpu()
                torch.save(saved, output/(cid+'_pair_scores.pt'))
    write_csv(output/'predictions.csv', rows)
    report = dict(status='COMPLETE', complexes=len(graphs), residue_predictions=len(rows),
                  checkpoint_sha256=sha256(args.checkpoint), graph_manifest_sha256=sha256(args.manifest),
                  normalization_sha256=sha256(Path(args.manifest).resolve().parent/'normalization.json'),
                  threshold=float(cfg.threshold), classification_rule='probability > threshold', split=args.split)
    (output/'status.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
