"""Post hoc decomposition of the preregistered contrasts. Does not alter decisions."""
from pathlib import Path
import sys
import numpy as np
from scipy import stats


def show(name, x):
    conf = stats.ttest_1samp(x, 0).confidence_interval()
    print(f"{name}, {len(x)}, {x.mean():.9f}, {conf.low:.9f}, {conf.high:.9f}")


def main(results):
    for panel in ("test", "confirm"):
        print(panel, "exploratory only, raw probability units")
        print("contrast, lines, mean, lower95, upper95")
        with np.load(results/(panel+".npz"), allow_pickle=False) as z:
            s = z["bounds"][:, 0]
            for field, own, other, registered in [
                    ("sensor_drop", 1, 2, "sensor_localization"),
                    ("mem_drop", 2, 1, "memory_localization")]:
                x = z[field]
                mean = np.array([x[i, :, start:start+9].reshape(6, 18).mean(1)
                                 for i, start in enumerate(s)])
                a = mean[:, own]-mean[:, other]
                b = mean[:, own]-mean[:, 3]
                np.testing.assert_allclose((a+b)/2, z[registered], atol=1e-14)
                for w, condition in enumerate(["stable", "swap", "memory", "physical", "both", "joint"]):
                    if w:
                        show(field+"."+condition, mean[:, w])
                show(field+".target_minus_other_failure", a)
                show(field+".target_minus_physical", b)
        print()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
