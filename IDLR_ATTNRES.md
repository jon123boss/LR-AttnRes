# IDLR-AttnRes experiments

The 0.5B launcher uses the repository's 24-layer, 1,024-wide pre-norm trainer. It defaults to eight history blocks, rank 128, context 2,048, token-attention QK normalization, 262,144 prediction targets per update, and 38,146 updates. The two arms use the same seed, token shards, and schedule. Use separate output directories.

The static block control uses one zero-initialized query vector per read. IDLR adds a feature-dependent correction from either the last raw sublayer output or the write at the block boundary. Both use the RMS-normalized last `r` channels of each source as keys and mix the full-width raw values. Within a block the partial sum is also an eligible source.

| Arm | Query and score |
| --- | --- |
| `paper-block` | Static query, block sums, unit scale |
| `paper-full` | Static query, individual writes, unit scale |
| `boundary-aligned-bias-outside` | `b + a * RMSNorm(s) / sqrt(r)` with both vectors initialized to zero |
| `boundary-aligned-zero-ab` | `RMSNorm(a * s + b)` with zero gain and bias, scale `1/sqrt(r)` |
| `boundary-aligned-zero-ab-direct` | Same routing equation with one CUDA read at a time |
| `boundary-aligned-zero-ab-no-rms` | Unnormalized query, scale `1/sqrt(r)` |
| `boundary-aligned-zero-ab-no-rms-unit-scale` | Unnormalized query, unit scale |
| `boundary-aligned-zero-ab-no-rms-bias-scale` | `a * s + sqrt(r) * b` with scale `1/sqrt(r)` |
| `latest-zero-ab-no-rms-unit-scale` | Unnormalized diagonal gain on the previous raw write, unit scale |
| `latest-dense-query` | Full-rank correction on the previous raw write, unit scale |

Aligned queries refresh at each actual history-block boundary. With the default geometry they refresh every six writes. The historical `boundary-zero-ab` and `boundary-zero-ab-no-rms` presets refresh every eight reads while the history blocks still flush every six writes. Other historical controls include `boundary`, `latest`, `shared-tail`, `no-a` (fixed unit gain), `no-b`, `no-rms`, and the shared and scalar gain/bias arms. See [recipe definitions](idlr_routing.py) for exact settings.

## Run a matched pair

Use the CUDA 13.0 BF16 environment with PyTorch and FlashAttention described in [the runtime guide](FUSED_ATTNRES.md). Install the routed kernel in the IDLR environment with `python -m pip install -r requirements-idlr-cu13.txt`. The older trainer modes using Fast-AttnRes 2.0.1 have their own environment. Aligned boundary recipes use grouped history gradients in CUDA BF16 training whenever the source pointers and padded tile fit. Direct recipes and evaluation use per-read routing. CPU and MPS use the Torch reference.

For the 1B model, keep the data, token budget, optimizer and compile arguments from the existing training command. Add these model and routing flags for bias-outside IDLR:

```bash
--n_layer 24 --n_head 24 --n_embd 1536 --mlp_hidden_dim 4224 \
--attnres_num_blocks 8 --lrid_rank 384 \
--depth-query-variant boundary-aligned-bias-outside \
--no-use_attnres --no-use_fused_attnres
```

The checkpoint records the resolved recipe and the `training_runtime.depth_query.grouped_history` flag. The historical 1B batches were four sequences per device and four local accumulation steps on eight ranks.

Point `DATA` at the same prepared `finewebedu_train_*.bin` and `finewebedu_val_*.bin` uint32 shards for both arms. The launcher runs in the current environment. Use `--wandb` to enable tracking, `--plan` to print the resolved command, and `--resume` to use an existing checkpoint. The trainer saves the variant, rank, geometry, and runtime in the checkpoint.

```bash
python -m scripts.run_idlr --data "$DATA" --out runs/lr-r128-b8 --arm paper-block --plan
python -m scripts.run_idlr --data "$DATA" --out runs/idlr-r128-b8 \
  --arm boundary-aligned-zero-ab-no-rms-unit-scale --plan
```

## Latest evidence

The compact 15M FineWeb comparison used a separate harness and ran for 153.6M targets on MPS. From scratch, the full-rank query beat static by 0.00445 and 0.00363 CE on two early holdouts at 30.72M. On the reserved panel at the epoch endpoint it reached 2.86628 CE versus 2.86528 for static. On an earlier frozen backbone, full-rank gains beat equal-data bias-only fitting by 0.00810 and 0.00833 CE. These are one-seed diagnostic results. The 0.5B presets remain to be qualified together on this branch.
