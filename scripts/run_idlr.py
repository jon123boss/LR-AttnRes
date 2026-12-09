"""Plan or run one 0.5B Block LR-AttnRes or IDLR-AttnRes training recipe."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from idlr_routing import RECIPES, depth_block_ends


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=tuple(RECIPES))
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    recipe = RECIPES[args.arm]
    if not 1 <= args.rank <= 1024 or (recipe.layout == "split" and (args.rank % 2 or args.rank >= 512)):
        parser.error("Invalid rank for the selected layout at width 1024")
    try:
        depth_block_ends(48, args.blocks)
    except ValueError as exc:
        parser.error(str(exc))
    command = [
        sys.executable, "train.py", "--depth-query-variant", args.arm,
        "--dataset_dir", str(args.data.resolve()), "--out_dir", str(args.out.resolve()),
        "--attnres_num_blocks", str(args.blocks), "--lrid_rank", str(args.rank),
        "--batch_size", "16", "--grad_accum_steps", "8", "--doc_mask_static_max_seqlen", "2048",
        "--init_from", "resume" if args.resume else "scratch", "--ckpt_interval", "500",
        "--no-torch_compile", "--no-torch_compile_max_autotune", "--no-full_run",
        "--no-wandb_log_checkpoints", "--wandb_log" if args.wandb else "--no-wandb_log",
    ]
    print(shlex.join(command), flush=True)
    if not args.plan:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
