import tempfile, unittest
from pathlib import Path
import numpy as np
from sfagen.autoconfig import robot_section

J = '<link name="{s}{i}"/><joint name="{s}_joint{i}" type="{t}"><parent link="{p}"/><child link="{s}{i}"/><origin xyz="0 {y} 0.1"/><axis xyz="0 0 1"/><limit lower="0" upper="0.04" effort="1" velocity="1"/></joint>'


class ShortSideNames(unittest.TestCase):
    def test_RJ_LJ_interleaved(self):
        x = '<robot name="r"><link name="base"/>'
        for s, y in (("left", .2), ("right", -.2)):
            x += J.format(s=s, i=1, t="revolute", p="base", y=y) + J.format(s=s, i=2, t="revolute", p=f"{s}1", y=0)
            x += J.format(s=s, i=3, t="prismatic", p=f"{s}2", y=0).replace(f'name="{s}_joint3"', f'name="{s}_finger"')
        names = ["RJ1.pos", "LJ1.pos", "RJ2.pos", "LJ2.pos", "RJ3.pos", "LJ3.pos"]
        states = np.zeros((2, 6))
        with tempfile.TemporaryDirectory() as d:
            u = Path(d) / "r.urdf"; u.write_text(x + "</robot>")
            rob = robot_section(u, [], {"features": {"observation.state": {"names": names, "shape": [6]}}}, states, states, strict=True)[0]
        self.assertEqual(rob["arms"]["R"]["state_indices"], [0, 2]); self.assertEqual(rob["arms"]["R"]["gripper"]["state_index"], 4)
        self.assertEqual(rob["arms"]["L"]["state_indices"], [1, 3]); self.assertEqual(rob["arms"]["L"]["gripper"]["state_index"], 5)


if __name__ == "__main__":
    unittest.main()
