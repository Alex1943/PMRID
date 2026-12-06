# PMRID single RAW comparison baseline

`run_raw.py` trains the original PyTorch `models/net_torch.py` network on one
DatasetGen packed RAW input per sample. The network remains 4-channel with its
original residual output. No PMRID phone ISO normalization or original BGGR
benchmark ISP is applied. Inputs are uint16 / 1023; GT is floating linear HDR.
`alignratio.npy` is validated only. Training uses Bracketing-style L1 on
`mu(clamp(pred/16, min=0))` and `mu(clamp(gt/16, 0, 1))`, with `mu=5000`.

The config uses OneRestore's DatasetGen 1.3 Linux dataset and ISP paths. Train
selects manifest `split=train`; every saved checkpoint is evaluated on the
manifest `split=test` using DatasetGen's learned-demosaic `RawMetricProtocol`.
This is the official test set, so periodic scores are monitoring results and
should not be used as an independent validation set for checkpoint selection.
The four metrics and per-subset/overall sample counts go to CSV/JSON. RGB images
are 16-bit mu-law PNGs sampled independently within each subset; interval 30
saves positions 1, 31, 61, etc. `save_rgb_max: 0` means no limit.

From this directory in the `seesr` environment:

```bash
conda activate seesr
CUDA_VISIBLE_DEVICES=0 python run_raw.py train --config options/raw_pmrid_v1.yaml
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29500 run_raw.py train --config options/raw_pmrid_v1.yaml
CUDA_VISIBLE_DEVICES=1 python run_raw.py test --config options/raw_pmrid_v1.yaml --checkpoint experiments/PMRID-v1.0-gt13/pmrid_raw_0400000.pth
```

## Test inference modes

Set `test.inference_mode` in `options/raw_pmrid_v1.yaml`:

- `patch` (current default): each network call receives exactly
  `dataset.patch_size` = 128 packed-RAW pixels in both dimensions. The test
  image is split into nonoverlapping patches; right and bottom edge patches
  are padded to 128 with reflection when possible, otherwise replication.
  Only valid pixels are copied back to their original positions. This preserves
  the original image size for the same full-image ISP and four metrics.
- `full`: the original whole-image inference. It pads only to a multiple of 16
  and crops the prediction back to the image size.
- `tile`: the original overlap-and-average tiling. Set `test.tile_size` to a
  positive multiple of 16, for example 128, and `test.tile_overlap` to a
  smaller nonnegative number, for example 32. Right/bottom edge calls can be
  smaller than `tile_size` before padding to a multiple of 16; this mode does
  not guarantee training-sized model inputs.

For example, change only these fields to select the old tiled test path:

```yaml
test:
  inference_mode: tile
  tile_size: 128
  tile_overlap: 32
```

Set `tile_size: 0` for `full` or `patch`. Reports record the effective mode,
and default result paths end in `full/`, `patch/`, or `tile128_ov32/` so the
results stay separate. Existing `full`-mode commands with `--tile-size N`
continue to use tiled inference and are reported as `tile`. The current config
accepts its own checkpoints and the earlier v1.0/v1.1 checkpoint names via
`test.checkpoint_experiment`. Fixed-patch stitching can expose seams because
it does not overlap patches; report its metrics separately from the other modes.

On Windows PowerShell, use `python run_raw.py train --gpu-ids 0` in the active
environment. For two GPUs, set `$env:CUDA_VISIBLE_DEVICES='0,1'` then run
`torchrun --nproc_per_node=2 run_raw.py train`.
`--gpu-ids` can select visible physical IDs for a single process. `--tile-size`
overrides the YAML tile size. Compare results only with the same inference
protocol.
`--save-rgb-interval`, `--save-rgb-max`, and `--no-save-rgb` override test PNG
settings. All samples remain in the metric calculation.

The 3.2 million patch budget gives 400000 steps on one GPU or 200000 on two,
at eight samples per GPU. Eight checkpoints are saved at equal step intervals,
and each triggers the complete test. The cosine scheduler follows the resolved
step count. Training records ETA, throughput, source YAML, environment, manifest
and demosaic hashes, Git state, and per-subset counts under `experiments/<name>`.
Use a new experiment name for a fresh run; an existing nonempty directory fails
instead of overwriting results. The local Windows sample dataset has no test
split, so it supports loader checks but not the formal train/test run.
