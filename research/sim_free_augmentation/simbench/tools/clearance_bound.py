"""Configuration-independent upper bound using two actual mesh vertices and a fixed revolute-joint pivot."""
import json
import sys
from pathlib import Path
import numpy as np
import pinocchio as pin
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sfagen"))
from sfagen.clearance import Clearance
from sfagen.context import Context


if __name__ == "__main__":
    ctx = Context(sys.argv[1], sys.argv[2])
    print(json.dumps(Clearance(ctx.robot).fixed_pivot_bound(), indent=2))
