"""Verify the release manifest and reproduce the manuscript outputs."""
import argparse
from pathlib import Path
import subprocess
import sys

from audit import filehash, run
from export_tables import main as export_tables

ROOT = Path(__file__).resolve().parent


def verify():
    for line in (ROOT / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if filehash(ROOT / name) != digest:
            raise ValueError(f"SHA-256 mismatch: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-manifest", action="store_true",
                        help="check a freshly extracted archive before regenerating")
    parser.add_argument("--fresh-figure2", action="store_true",
                        help="also verify CPU predictions using the two external checkpoints")
    parser.add_argument("--with-figure2", action="store_true",
                        help="also audit and render the Figure 2 rasters from the reviewer supplement")
    args = parser.parse_args()
    if args.fresh_figure2 and not args.with_figure2:
        parser.error("--fresh-figure2 requires --with-figure2")
    if args.verify_manifest:
        verify()
    out = ROOT / "regenerated"
    out.mkdir(exist_ok=True)
    for script in ("cohort_rerun/analyze.py", "cohort_rerun/manuscript_stats.py",
                   "reviewer_controls/analyze_controls.py", "reviewer_triplets/analyze_triplets.py",
                   "reviewer_signed/analyze_signed.py"):
        command = [sys.executable, str(ROOT / "work" / script)]
        if script == "cohort_rerun/manuscript_stats.py" and not args.with_figure2:
            command.append("--skip-figure2")
        subprocess.run(command, cwd=ROOT, check=True)
    export_tables(out)
    run(out, fresh=args.fresh_figure2, with_figure2=args.with_figure2)
    subprocess.run([sys.executable, str(ROOT / "work/reviewer_non_extreme/analyze.py"), str(out)],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "work/reviewer_ranking/analyze.py"), str(out)],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "work/reviewer_precision/analyze.py"), str(out)],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT / "work/reviewer_perceptual/analyze.py"), str(out)],
                   cwd=ROOT, check=True)
    print("Tables 3–15, Figures 1 and 3, and the ordering checks are in regenerated/.")
    if args.with_figure2:
        print("Figure 2 and its raster checks are also in regenerated/.")


if __name__ == "__main__":
    main()
