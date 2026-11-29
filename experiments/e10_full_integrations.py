"""E10 - full sibling-surface integration report (fluidtech + TMU).

Runs EVERY capability of both sibling repositories through the
``venom.integrations.fluidtech_full`` / ``venom.integrations.tmu_full``
registries and writes the measured outcomes to an artifact.

    python experiments/e10_full_integrations.py            # both reports
    python experiments/e10_full_integrations.py --json out # artifact path

Honesty: the artifact records what actually ran on this machine, including
capabilities the sibling's own code cannot execute here (a missing CUDA
device, a torch incompatibility inside the sibling).  Nothing is tuned or
hidden; a capability that reports ``ok: False`` is a measurement too.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", default="e10_full_integrations.json",
                        help="artifact path (default: e10_full_integrations.json)")
    args = parser.parse_args()

    from venom.integrations._loader import mode
    from venom.integrations.fluidtech_full import (FLUIDTECH_FULL_CONTRACT,
                                                   fluidtech_full_report)
    from venom.integrations.tmu_full import TMU_FULL_CONTRACT, tmu_full_report

    fluid = fluidtech_full_report()
    tmu = tmu_full_report()

    artifact = {
        "experiment": "e10_full_integrations",
        "what": "full capability-surface report for the fluidtech and TMU "
                "siblings - every module of both repos wired, every "
                "capability executed and reported as measured",
        "fluidtech": {
            "mode": mode("fluidtech") if mode("fluidtech") != "missing"
                    else fluid.get("mode"),
            "ok_count": fluid["ok_count"], "total": fluid["total"],
            "capabilities": fluid["capabilities"],
            "contract": FLUIDTECH_FULL_CONTRACT,
        },
        "tmu": {
            "mode": mode("tmu") if mode("tmu") != "missing" else tmu.get("mode"),
            "ok_count": tmu["ok_count"], "total": tmu["total"],
            "capabilities": tmu["capabilities"],
            "contract": TMU_FULL_CONTRACT,
        },
    }

    with open(args.json, "w") as fh:
        json.dump(artifact, fh, indent=2, default=str)

    for label, rep in (("fluidtech", fluid), ("tmu", tmu)):
        print("== {} : {}/{} capabilities ok".format(label, rep["ok_count"],
                                                     rep["total"]))
        for name, cap in rep["capabilities"].items():
            mark = " OK " if cap.get("ok") else "FAIL"
            extra = "" if cap.get("ok") else "  <- {}".format(cap.get("error"))
            print("  [{}] {:22s}{}".format(mark, name, extra))

    print("\nartifact written to", args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
