import sys, xacro
share, preset, out = sys.argv[1:4]
doc = xacro.process_file(f"{share}/urdf/openarm.urdf.xacro", mappings={"robot_preset": preset})
open(out, "w").write(doc.toprettyxml(indent="  "))
