"""One command reproduces every number:   python run_all.py

Change a setting for one run:           python run_all.py --set evaluation.enroll_images=3
Use another settings file:              python run_all.py --config my_config.yaml
Run only some stages (for debugging):   python run_all.py --only checks audit
Write outputs somewhere else:           python run_all.py --out outputs/try_k3
"""
import argparse
import importlib
import sys
import time

import yaml

from src.config import load_config
from src.data import load_kit
from src.utils import ROOT, Context, resolve, run_info, save_json, stage_rng

# Stage name -> module. Each module has run(ctx) that returns a dict of results.
STAGES = {
    "checks": "src.stages.checks",
    "audit": "src.stages.audit",
    "inspect_data": "src.stages.inspect_data",
    "evaluate": "src.stages.evaluate",
    "operating_point": "src.stages.operating_point",
}


def main(argv=None):
    ap = argparse.ArgumentParser(description="CVCY-DBG2: audit of the vendor's cattle re-identification model")
    ap.add_argument("--config", default=str(ROOT / "config.yaml"), help="settings file (default: config.yaml)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one setting, e.g. --set evaluation.enroll_images=3 (repeatable)")
    ap.add_argument("--only", nargs="+", choices=list(STAGES), help="run only these stages")
    ap.add_argument("--out", help="output folder (default: output_dir in the config)")
    args = ap.parse_args(argv)

    try:
        cfg = load_config(args.config, args.set)
    except (KeyError, ValueError) as e:
        sys.exit(f"Settings error: {e.args[0]}")
    stages = args.only or cfg["stages"]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        sys.exit(f"Unknown stages in config: {unknown}. Known: {list(STAGES)}")

    out_dir = resolve(args.out or cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save exactly what was run, so every number can be traced back to its settings.
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    save_json(run_info(cfg, sys.argv), out_dir / "run_info.json")

    print(f"Data source: {cfg['data']['source']} | seed: {cfg['seed']} | outputs: {out_dir}")
    kit = load_kit(cfg, stage_rng(cfg["seed"], "data"))
    ctx = Context(cfg=cfg, kit=kit, out_dir=out_dir)

    results = ctx.results              # later stages (audit) can read earlier results
    for name in stages:
        start = time.time()
        print(f"[{name}]")
        results[name] = importlib.import_module(STAGES[name]).run(ctx)
        print(f"  done in {time.time() - start:.1f}s")

    save_json(results, out_dir / "results.json")
    if args.only:
        print("Note: only some stages ran. Run without --only to reproduce everything.")
    print(f"All outputs in {out_dir}")


if __name__ == "__main__":
    main()
