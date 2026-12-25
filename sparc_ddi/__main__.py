"""Named entry points for SPARC-DDI paper experiments."""

import argparse
import runpy
import sys
from pathlib import Path

EXPERIMENTS = {
    "baseline": "train_ddi86",
    "train": "run_v2_race_b_v3",
    "calibrate": "run_v2_stage6_unified_ours",
    "evaluate": "run_v2_stage7_plan_b_hardening",
    "analysis": "run_v2_stage8_analysis",
    "explain": "run_v2_stage9_interpretability_stats",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", *EXPERIMENTS])
    parser.add_argument(
        "options", nargs=argparse.REMAINDER, help="Options for the selected experiment"
    )
    args = parser.parse_args()
    if args.command == "smoke":
        if args.options:
            parser.error("smoke takes no arguments")
        from .smoke import main as smoke

        smoke()
        return

    folder = Path(__file__).resolve().parents[1] / "drugbank_test"
    script = folder / (EXPERIMENTS[args.command] + ".py")
    sys.path.insert(0, str(folder))
    sys.argv = [str(script), *args.options]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
