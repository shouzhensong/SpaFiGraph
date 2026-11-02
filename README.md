# V3 Epitope Prediction

Complete V3 implementation for antibody-conditioned residue-level epitope
prediction: PDB processing, 105D residue features, isolated-partner 7D shape
features, model, complete training objectives, frozen-checkpoint inference and
saved-prediction evaluation.

[中文说明](README_zh.md) · [Data format](docs/DATA_FORMAT.md) ·
[Architecture](docs/ARCHITECTURE.md) · [Reproduction](docs/REPRODUCTION.md) ·
[Validation](docs/VALIDATION.md) · [Licensing status](LICENSE-NOTICE.md)

**Licensing is pending at the owner's request.** No repository-wide open-source
license has been selected. The folder is organized for GitHub distribution;
public visibility alone does not grant reuse rights. See the licensing notice
and upstream attribution before redistribution or reuse.

## Repository layout

```text
model/v3.py                 Complete model entry: SpatialFingerprintV3
model/encoder.py            Parallel EGNN + bidirectional cross-attention
model/decoder.py            Bidirectional decoder and pair-scoring head
model/cdr_mil.py            CDR hierarchical pooling
model/surface_shape.py      7D -> 105D residual input adapters
model/spatial_fingerprint.py Fingerprint parent and native hook order
model/loss.py               Preserved native main-task objective
data/raad.py                Frozen 105D node / 100D edge feature construction
data/shape.py               Isolated-partner SASA and local shape descriptors
data/prepare.py             PDB + explicit CDR annotation -> prepared graphs
v3/objective.py             Fingerprint, region and differential objectives
preprocess.py               Data preparation CLI
train.py                    TRAIN/validation-only training CLI
predict.py                  Frozen-checkpoint prediction CLI
evaluate.py                 Pooled and complex-macro metrics
scripts/                    TRAIN pair-bank and batch-manifest generation
configs/                    Actual ratio/group V3 architecture and loss settings
assets/                     Original TRAIN-fitted ratio/group shape statistics
checkpoints/manifest.json   Six validation-selected weights and checksums
environment/                CPU / CUDA 12.1 dependency specifications
tests/                      Artificial-geometry CPU integration tests
docs/                       Formats, provenance, limitations and verification
```

The active V3 has 5,390,201 parameters, of which 5,390,073 are trainable. The
released configuration uses residue graphs and `use_plm: false`; it does not
require ESM or AntiBERTy embeddings.

## Installation

Reference platform: Linux x86-64, Python 3.10, PyTorch 2.2.1 and PyG 2.5.1.

```bash
conda env create -f environment.yml
conda activate v3-epitope
# CPU:
python -m pip install -r environment/requirements-cpu.txt
# OR CUDA 12.1, in a separate environment:
# python -m pip install -r environment/requirements-cu121.txt
```

The wheel combinations follow the official
[PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/)
and [PyG CPU](https://data.pyg.org/whl/torch-2.2.0+cpu.html) /
[CUDA 12.1](https://data.pyg.org/whl/torch-2.2.0+cu121.html) wheel indexes.
`environment/reference_versions.json` records the existing validation runtime;
that runtime has extra historical packages that this portable implementation
does not require. See validation notes for the extent of installation testing.

## Software smoke test

```bash
python tests/smoke.py --output-dir runs/artificial_smoke
```

This generates artificial PDB geometry, computes features, checks supervision
independence and batching, executes two CPU optimizer steps with all four
objective groups, reloads the checkpoint, exports predictions and computes
metrics. It is a software test, not a biological dataset or a performance result.
Output directories must be new; commands refuse to overwrite existing runs.

## Prepare structures

Fill an input CSV using `examples/input_manifest.csv` and the format in
`docs/DATA_FORMAT.md`. Provide explicit canonical CDR annotations, with insertion
codes, using `examples/cdr.csv`. Multiple chain IDs are separated by semicolons.
The antigen includes all selected observed residues with CA; the antibody graph
contains the annotated CDR residues. Shape context uses the complete selected
antibody chains, including framework residues.

For training on your own data, fit normalization on TRAIN rows only:

```bash
python preprocess.py --manifest my_inputs/input_manifest.csv \
  --output-dir datasets/prepared --fit-normalization
```

For inference with an original ratio checkpoint, reuse its original statistics:

```bash
python preprocess.py --manifest my_inputs/input_manifest.csv \
  --output-dir datasets/query \
  --normalization assets/normalization_ratio.json
```

Use `assets/normalization_group.json` with group checkpoints. All preprocessing
paths inside the input CSV are resolved relative to that CSV. No external
feature downloads or antibody-numbering heuristics are invoked automatically.

## Train the complete V3

Curate one-to-one antigen residue alignments between TRAIN complexes sharing the
same antigen. Then build differential targets and freeze the batch order:

```bash
python scripts/build_pair_bank.py --manifest datasets/prepared/manifest.csv \
  --alignments my_inputs/alignments.csv --output datasets/pair_bank.csv
python scripts/build_training_manifests.py \
  --manifest datasets/prepared/manifest.csv --pair-bank datasets/pair_bank.csv \
  --output-dir datasets/training_manifests
python train.py --manifest datasets/prepared/manifest.csv \
  --normalization datasets/prepared/normalization.json \
  --config configs/v3_ratio.yaml --seed 42 --device cpu \
  --pair-bank datasets/pair_bank.csv \
  --batch-manifest datasets/training_manifests/batch_manifest_seed42.csv \
  --output-dir runs/ratio_seed42
```

Select an explicitly allocated logical CUDA device when GPU training is desired.
Repeat with seeds 123 and 456 for three independent runs. These are independent
seeds, not cross-validation folds. For group training, supply group-disjoint
split assignments, fit group-TRAIN normalization and use `configs/v3_group.yaml`.
The configuration file does not create or validate biological family splits.

The full objective is the preserved native main-task loss plus fingerprint
contrastive loss (0.05), region continuity/boundary loss (0.02), and an independent
TRAIN differential-pair loss (1.0). Validation uses only the native main-task
loss. Adam, ReduceLROnPlateau, maximum 130 epochs, batch 8, early-stopping patience
10 and min_delta 0.0001 are supplied. Best checkpoints use the strict minimum
validation loss; min_delta applies to early stopping only.

An explicitly different `--main-only` recipe is available when no differential
pair supervision exists. It is recorded as such and must not be reported as the
original complete training recipe. Historical exact replay additionally requires
the original frozen graphs, splits, ordered manifests and runtime; see
`docs/REPRODUCTION.md`.

## Predict and evaluate

Six original validation-selected inference weights accompany the local full
distribution: ratio/group × seeds 42/123/456. Weight tensors are identical to
the original checkpoints; optimizer states, host paths and RNG objects were
removed. Their exported file hashes therefore differ from the original file
hashes. Both hashes are recorded in `checkpoints/manifest.json`.

```bash
python predict.py --manifest datasets/query/manifest.csv \
  --checkpoint checkpoints/v3_ratio_seed42.pt \
  --split predict --device cpu --output-dir predictions/query_seed42
```

Prediction CSVs include complex ID, side, node index, PDB residue keys,
probability, fixed-threshold prediction (`probability > 0.3`) and optional truth.
`--save-pair-scores` also exports pair logits and fingerprint/region diagnostics.
The affinity head scores residue pairs; it is not a calibrated Kd/pKd regressor.

To evaluate explicitly labeled TEST graphs:

```bash
python predict.py --manifest datasets/prepared/manifest.csv \
  --checkpoint runs/ratio_seed42/best.pt --split test --device cpu \
  --output-dir predictions/test_seed42
python evaluate.py --predictions predictions/test_seed42/predictions.csv \
  --output-dir predictions/test_seed42_metrics
```

Metrics refer to the exact nodes in the prepared manifest. They do not
automatically recreate the original surface subset or a literature-model common
coverage panel. Undefined AP/AUC values are retained as missing, with macro valid
counts. Only load trusted PyTorch graph/checkpoint files.

## GitHub distribution

Commit the source tree and metadata. `.gitignore` excludes local datasets, run
outputs and binary checkpoints. Publish the six `.pt` files or the separate
weights ZIP as a GitHub Release asset, together with `checkpoints/manifest.json`.
The source ZIP and weights ZIP can be extracted into the same parent directory.
There is no fabricated download URL; the owner must create the repository/release
before a public download link can be added. No repository was created by this
packaging task.

The repository-wide license remains unspecified at the owner's request. Add
appropriate terms covering upstream and new contributions before presenting it
as OSI-licensed open source.

## Attribution

Built on [EpiFormer](https://github.com/mansoor181/epiformer), reference commit
`f420745e28adf759ccdab327d06459da9a9382fe`. See
`THIRD_PARTY_NOTICES.md` and `docs/source_provenance.json`. No unpublished
manuscript title, author list, DOI or performance claim has been invented.
