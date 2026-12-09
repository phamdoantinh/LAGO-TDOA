"""Command line: python lago.py {prepare|run|inspect|plot|compare} ..."""
import argparse
import traceback

from .config import SETS, VARIANTS, apply_variant
from .paths import P, log

DESCRIPTION = """LAGO family: three variants of block 1 (prior network) behind one pipeline.

  lago         Linear CIR embedding + 4-layer encoder + causal temporal transformer (16 packets)
  sia        same encoder, temporal transformer replaced by an SIA-LSTM (stream / window inference)
  sia_cnnae  SIA-LSTM + 1D-CNN autoencoder CIR embedding + 1 encoder layer

Blocks 2-4 (link network, window solver, online calibration) are identical in all variants.

Commands:
  prepare --raw <root>            raw RACKS / RACKS2 -> cache/ (shared by all variants, run once)
  run     --variant V [--smoke] [--epochs N] [--folds 0,1] [--infer stream|window] [--tag T]
                                  train + evaluate -> runs*/ (results.json, REPORT.md, plots/)
  inspect --variant V --set RACKS --packet 5918
                                  every intermediate value of one packet
  plot    --variant V             (re)draw the loss / validation plots of a finished or partial run
  compare [--tag T]               side-by-side tables and plots of all finished variants -> compare/
"""


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--variant", choices=list(VARIANTS), default="lago")
    common.add_argument("--tag", default=None, help="suffix of the output folder, e.g. runs_sia_trial")
    common.add_argument("--out", default=None, help="output folder (overrides --variant / --tag)")
    common.add_argument("--cache", default=None, help="prepared tensors (default: ./cache)")
    ap = argparse.ArgumentParser(description=DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", parents=[common])
    p.add_argument("--raw", required=True, help="dataset root with RACKS/ and RACKS2/")
    p = sub.add_parser("run", parents=[common])
    p.add_argument("--smoke", action="store_true", help="2 folds x 2 epochs into runs*_smoke/: checks the pipeline only")
    p.add_argument("--epochs", type=int, default=None, help="prior epochs (default 350)")
    p.add_argument("--folds", default=None, help="comma separated folds, e.g. 0,1 (default all 5)")
    p.add_argument("--infer", choices=("stream", "window"), default=None, help="SIA variants: whole sequence or last 24 packets")
    p = sub.add_parser("inspect", parents=[common])
    p.add_argument("--set", choices=SETS, default="RACKS")
    p.add_argument("--packet", type=int, default=5918, help="index in time order")
    p.add_argument("--infer", choices=("stream", "window"), default=None)
    p.add_argument("--fold", type=int, default=0, help="model used for RACKS2 packets (RACKS packets use the model that never saw them)")
    sub.add_parser("plot", parents=[common])
    p = sub.add_parser("compare")
    p.add_argument("--tag", default=None)
    args = ap.parse_args()

    if args.command == "compare":
        from .evaluation.compare import compare
        compare(args.tag)
        return
    tag = args.tag or ("smoke" if getattr(args, "smoke", False) else None)
    apply_variant(args.variant, getattr(args, "infer", None), args.out, args.cache, tag)
    if args.command == "prepare":
        P.out = P.cache                                      # prepare is variant independent: log next to the cache
    P.out.mkdir(parents=True, exist_ok=True)
    if args.command == "run":
        for flag in ("DONE", "FAILED"):
            (P.out / flag).unlink(missing_ok=True)
    try:
        if args.command == "prepare":
            from .data.prepare import cmd_prepare
            cmd_prepare(args)
        elif args.command == "run":
            from .commands.run import cmd_run
            cmd_run(args)
        elif args.command == "inspect":
            from .commands.inspect_packet import cmd_inspect
            cmd_inspect(args)
        elif args.command == "plot":
            from .evaluation.plots import plot_variant
            for f in plot_variant(P.out, title=args.variant):
                print(f)
    except BaseException as exc:
        if not isinstance(exc, SystemExit):
            (P.out / "FAILED").write_text(traceback.format_exc(), encoding="utf-8")
            log(traceback.format_exc())
        raise
