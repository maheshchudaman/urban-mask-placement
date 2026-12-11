"""Recheck CamVid sequence eligibility from the pinned source archive."""
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "work/matched_placement"))
from camvid_replication import SEQUENCES, prepare

ARCHIVE = ROOT / "tmp/urban_full/camvid"


def main():
    candidates, eligible, sampled, regenerated = prepare(ARCHIVE / "camvid.zip")
    reference = json.loads((ARCHIVE / "results/summary.json").read_text())
    assert candidates == reference["candidate_images"] and eligible == reference["eligible_images"]
    for name in ("candidate_by_sequence", "eligible_by_sequence", "archive_revision"):
        assert regenerated[name] == reference[name]
    with (ARCHIVE / "results/per_image.csv").open() as stream:
        expected = {r["image"] for r in csv.DictReader(stream)}
    assert {r[0] for r in sampled} == expected
    with (HERE / "camvid_eligibility_by_sequence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("sequence", "candidate", "eligible", "eligible_percent", "evaluated"))
        for seq in SEQUENCES:
            n = regenerated["candidate_by_sequence"][seq]
            e = regenerated["eligible_by_sequence"][seq]
            writer.writerow((seq, n, e, 100 * e / n, 32))
    print(f"CamVid eligibility and all 128 selected frames independently verified ({eligible}/{candidates}).")


if __name__ == "__main__":
    main()
