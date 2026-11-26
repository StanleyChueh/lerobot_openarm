"""R11 arena geometry: frame round trip, spawn rules, and the source demos lying inside their task's arena."""
import importlib.util, unittest
from pathlib import Path

import numpy as np, yaml

SB = Path(__file__).resolve().parents[2] / "simbench"
spec = importlib.util.spec_from_file_location("r11_arena", SB / "tools/r11_arena.py"); A = importlib.util.module_from_spec(spec); spec.loader.exec_module(A)


class ArenaTest(unittest.TestCase):
    def test_frame_round_trip_and_handover_box(self):
        w = np.array([[-0.25, 0.0], [-0.05, 0.25]])
        np.testing.assert_allclose(A.to_world(A.to_robot(w)), w, atol=1e-9)
        r = A.to_robot(w)  # robot x = world y + 0.65, robot y = -world x
        np.testing.assert_allclose(r, [[0.65, 0.25], [0.9, 0.05]], atol=2e-3)

    def test_spawn_rules(self):
        self.assertTrue(A.inside("stack_blocks_two", [[0.2, -0.05]])[0])
        self.assertFalse(A.inside("stack_blocks_two", [[0.02, -0.05]])[0])   # |x| < 0.05
        self.assertFalse(A.inside("stack_blocks_two", [[0.1, 0.03]])[0])     # ylim_prop: |x| < 0.15 and y > 0
        self.assertFalse(A.inside("move_can_pot", [[0.2, 0.06]])[0])         # within 0.3 of the pot
        self.assertTrue(A.inside("move_can_pot", [[0.29, 0.1]])[0])

    def test_sources_inside_arena(self):
        for task in ("handover_block", "place_empty_cup", "stack_blocks_two"):
            cfg = yaml.safe_load((A.C / f"{task}_{A.groups(task)[0]}.yaml").read_text())
            src = np.array(list(cfg["variations"]["object_targets"]["source_positions_xy_m"].values()), float)
            cells = set(A.arena_cells(task))
            inside = sum(A.cell(p) in cells for p in src)
            self.assertGreaterEqual(inside, 9, task)  # source positions are reconstruction estimates (cm error)


if __name__ == "__main__":
    unittest.main()
