"""Serial launcher for hosts where OpenMP workers cannot use shared memory."""
from pathlib import Path
import sys
import pilot


def main(out):
    pilot.check_sources()
    out.mkdir(exist_ok=False)
    rows = []
    for seed in pilot.SEEDS:
        rows.extend(pilot.one((out, seed)))
    pilot.run.write(out/'metrics.json', rows)
    pilot.run.write(out/'summary.json', pilot.summary(rows))
    print("Archived 6 models and 144 trajectories, no formal verdicts.")


if __name__ == '__main__':
    if len(sys.argv) != 2 or not __debug__:
        raise SystemExit('python3 -B serial.py NEW_RESULTS')
    main(Path(sys.argv[1]))
