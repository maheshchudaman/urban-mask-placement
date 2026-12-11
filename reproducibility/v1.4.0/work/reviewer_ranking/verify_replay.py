"""Compare a repeated seed replay to the corresponding frozen inference rows."""
import sys
from pathlib import Path
from analyze import loc, records

replay = records(Path(sys.argv[1]))
frozen = {loc(row): row for row in records(Path(sys.argv[2]))}
assert len(replay) == 3
for row in replay:
    assert row == frozen[loc(row)]
print(f"{len(replay)} masks reproduced all scores and decoded-pixel hashes exactly.")
