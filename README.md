# SpaFiGraph

SpaFiGraph predicts **which residues on an antigen are likely to be recognized by a given antibody**. It takes protein structures, chain assignments, and antibody complementarity-determining region (CDR) annotations as input. Predictions include residue probabilities and PDB identifiers so you can map scores back to the structure.

[Data format](docs/DATA_FORMAT.md) · [Architecture](docs/ARCHITECTURE.md) · [Reproduction](docs/REPRODUCTION.md) · [Validation](docs/VALIDATION.md) · [License notice](LICENSE-NOTICE.md)

## How it works

<p align="center">
  <img src="assets/spafigraph_architecture.png" alt="SpaFiGraph architecture showing antigen and antibody residue graphs, the encoder and decoder, spatial fingerprint matching, and fingerprint-guided local attention" width="100%">
</p>

SpaFiGraph builds separate residue graphs for the antigen and antibody. Each node combines a 105-dimensional residue descriptor with seven shape features computed for each binding partner in isolation. The encoder uses relation-specific graph message passing and bidirectional cross-attention. The decoder produces a score for each antigen–antibody residue pair.

Two modules refine these scores. **Spatial Fingerprint Matching (SFM)** compares residue fingerprints across the two proteins. **Fingerprint-Guided Local Attention (FGLA)** uses the resulting antibody context to weigh nearby antigen residues and adjust individual pair scores. Hierarchical CDR pooling converts the refined scores into residue-level predictions.

The V3 configuration uses `use_plm: false`. It requires no ESM or AntiBERTy embeddings. The model has 5,390,201 parameters, including 5,390,073 trainable parameters.

## Installation

The reference platform is Linux x86-64 with Python 3.10, PyTorch 2.2.1, and PyTorch Geometric 2.5.1. Run all commands from the repository root. Use a fresh output directory for each run. The commands refuse to overwrite existing runs.

```bash
conda env create -f environment.yml
conda activate v3-epitope
```

Install **one** dependency set per environment.

**CPU**

```bash
python -m pip install -r environment/requirements-cpu.txt
```

**CUDA 12.1**

```bash
python -m pip install -r environment/requirements-cu121.txt
```

For package compatibility, see the [PyTorch version guide](https://pytorch.org/get-started/previous-versions/) and the PyG wheel indexes for [CPU](https://data.pyg.org/whl/torch-2.2.0+cpu.html) and [CUDA 12.1](https://data.pyg.org/whl/torch-2.2.0+cu121.html). The [reference environment](environment/reference_versions.json) includes additional historical dependencies. See [Validation](docs/VALIDATION.md) for the installation checks performed.

### Check the installation

```bash
python tests/smoke.py --output-dir runs/artificial_smoke
```

This CPU smoke test generates synthetic structures, computes features, checks batching and separation of input features from supervision, and runs two optimizer steps with all four loss components. It then reloads the checkpoint, exports predictions, and evaluates them. The resulting metrics only verify the software workflow.

## Predict epitopes with a pretrained model

### 1. Prepare the input files

Use [the input manifest](examples/input_manifest.csv) and [the CDR annotation file](examples/cdr.csv) as templates. The examples below assume your files are in `my_inputs/`.

- Specify the PDB structure and chain IDs for each complex. Separate multiple chain IDs with semicolons. Paths in the manifest are relative to the CSV file.
- Provide explicit canonical CDR annotations, including residue insertion codes. Preprocessing does not infer antibody numbering or download external features.
- Set the split to `predict` for the unlabeled example below.

The antigen graph includes all selected observed residues with a Cα atom. The antibody graph includes only annotated CDR residues. The shape calculation uses the full selected antibody chains, including framework residues. See [Data format](docs/DATA_FORMAT.md) for the complete input specification.

### 2. Match the checkpoint to its normalization statistics

The full distribution contains six validation-selected checkpoints, one for each split and training seed (42, 123, and 456). Check that the weights are available locally before running inference. The table shows seed 42.

| Split | Checkpoint | Training-set statistics |
|---|---|---|
| Ratio | `checkpoints/v3_ratio_seed42.pt` | `assets/normalization_ratio.json` |
| Group | `checkpoints/v3_group_seed42.pt` | `assets/normalization_group.json` |

Reuse the statistics from the checkpoint's training split. Do not fit normalization on query structures. Only load trusted PyTorch graphs and checkpoints.

### 3. Preprocess and predict

The following example uses the Ratio checkpoint trained with seed 42.

```bash
python preprocess.py --manifest my_inputs/input_manifest.csv \
  --output-dir datasets/query \
  --normalization assets/normalization_ratio.json
```

```bash
python predict.py --manifest datasets/query/manifest.csv \
  --checkpoint checkpoints/v3_ratio_seed42.pt \
  --split predict --device cpu --output-dir predictions/query_seed42
```

The output CSV contains the complex ID, molecular side, node index, PDB residue identifiers, predicted probability, and binary prediction (`probability > 0.3`). Ground-truth labels are included when available.

Add `--save-pair-scores` to the prediction command to export residue-pair logits and diagnostics for SFM and FGLA. Pair scores describe predicted contacts. They do not estimate binding affinity in Kd or pKd units.

## Train on your own data

### 1. Assign splits and fit normalization

Assign training, validation, and test examples before preprocessing. For a Group experiment, keep biological groups disjoint across splits. The configuration file does not construct or verify these groups.

```bash
python preprocess.py --manifest my_inputs/input_manifest.csv \
  --output-dir datasets/prepared --fit-normalization
```

This fits normalization using training rows only. If you change the split assignments, fit the statistics again in a new output directory.

### 2. Build training pairs and train

The full training objective requires pairs of training complexes that share an antigen. Supply one-to-one antigen residue correspondences in `my_inputs/alignments.csv`. The commands below build the pair bank, fix the batch order, and train a Ratio model.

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

For GPU training, select a logical CUDA device allocated to your job. For Group training, use `configs/v3_group.yaml` with the corresponding Group manifests and normalization statistics.

To reproduce the three-seed design, repeat training with seeds 123 and 456. Change `--seed`, the matching batch manifest, and the output directory together. These runs use independent random seeds on the same split.

### Training objective and checkpoint selection

| Loss component | Weight |
|---|---:|
| Main prediction loss | 1.0 |
| Fingerprint contrastive loss | 0.05 |
| Local continuity and boundary loss | 0.02 |
| Differential loss on paired training complexes | 1.0 |

Training uses Adam with ReduceLROnPlateau, a batch size of 8, and a maximum of 130 epochs. Validation uses only the main prediction loss. The checkpoint with the lowest validation loss is saved. Early stopping uses a patience of 10 epochs and a minimum improvement of 0.0001. This minimum applies only to early stopping.

If paired supervision is unavailable, `--main-only` runs a separate training recipe. Report it separately from full-objective training.

## Evaluate a labeled test set

This example evaluates the checkpoint from the training run above. The prepared manifest must contain labeled `test` rows.

```bash
python predict.py --manifest datasets/prepared/manifest.csv \
  --checkpoint runs/ratio_seed42/best.pt --split test --device cpu \
  --output-dir predictions/test_seed42
python evaluate.py --predictions predictions/test_seed42/predictions.csv \
  --output-dir predictions/test_seed42_metrics
```

Evaluation reports pooled metrics across residues and macro averages across complexes. Undefined AP and AUROC values remain missing, and the output records the number of valid complexes for each macro average.

**Check residue coverage before comparing results.** Evaluation uses the nodes in the prepared manifest. To reproduce a surface-only evaluation or a comparison across multiple methods, apply the corresponding residue mask explicitly.

## Reproducibility

The [checkpoint manifest](checkpoints/manifest.json) records hashes for both the original and exported files. The exported weights preserve the original model tensors. Removing optimizer states, host paths, and random-number-generator objects changes the file hashes.

Exact replay of historical runs also requires the original prepared graphs, split assignments, ordered batch manifests, and runtime. See [Reproduction](docs/REPRODUCTION.md) for details and [Validation](docs/VALIDATION.md) for verification scope.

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


