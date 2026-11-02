"""Compute pooled and per-complex metrics from saved predictions."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, matthews_corrcoef, precision_score, recall_score


def metrics(frame):
    y = frame.truth.to_numpy(dtype=int)
    p = frame.probability.to_numpy(dtype=float)
    pred = frame.prediction.to_numpy(dtype=int)
    return dict(AUC=float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
                AUPRC=float(average_precision_score(y, p)) if y.sum() else None,
                F1=float(f1_score(y, pred, zero_division=0)), MCC=float(matthews_corrcoef(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)), nodes=len(y), positives=int(y.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--output-dir', required=True)
    args = ap.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    df = pd.read_csv(args.predictions, keep_default_na=False)
    if (df.truth == '').any():
        raise ValueError('Evaluation requires explicit labels for every selected residue')
    df['truth'] = df.truth.astype(int)
    if df.duplicated(['complex_id', 'side', 'node_index']).any():
        raise ValueError('Duplicate residue keys')
    pooled = {side: metrics(g) for side, g in df.groupby('side')}
    per = [dict(complex_id=cid, side=side, **metrics(g)) for (cid, side), g in df.groupby(['complex_id', 'side'])]
    pd.DataFrame(per).to_csv(output/'per_complex.csv', index=False)
    macro = {}
    for side, group in pd.DataFrame(per).groupby('side'):
        macro[side] = {k: dict(mean=float(group[k].mean()) if group[k].notna().any() else None,
                               valid_complexes=int(group[k].notna().sum())) for k in ['AUC', 'AUPRC', 'F1', 'MCC', 'precision', 'recall']}
    (output/'summary.json').write_text(json.dumps(dict(pooled=pooled, macro=macro), indent=2)+'\n')


if __name__ == '__main__':
    main()
