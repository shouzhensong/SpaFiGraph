# Inference checkpoints

The full local distribution includes:

```text
v3_ratio_seed42.pt
v3_ratio_seed123.pt
v3_ratio_seed456.pt
v3_group_seed42.pt
v3_group_seed123.pt
v3_group_seed456.pt
```

Each is about 21 MiB and contains the native model_state_dict, portable model
config, matching TRAIN normalization and source-checkpoint hash. All model
tensors are identical to their original validation-selected checkpoints.
Optimizer/RNG states and host paths are excluded. These files support inference,
not resumption of the original optimizer trajectory.

`manifest.json` records split, seed, source epoch/validation loss, original SHA256,
exported SHA256 and file size. Ratio and group normalization must not be mixed.

Binary checkpoints are excluded from Git commits by `.gitignore`. For public
distribution, attach the separate weights ZIP to the repository's GitHub Release;
extract it alongside the source ZIP so the files land in this directory. No
unverified public download URL is embedded. See LICENSE-NOTICE.md for current
weight licensing status.
