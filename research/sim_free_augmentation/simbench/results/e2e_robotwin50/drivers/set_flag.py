"""set reconstruction.<key> = <value> in sfagen configs: set_flag.py KEY VALUE CFG [CFG ...]; KEY may be dotted (object_fit.support)"""
import sys, yaml
k, v = sys.argv[1], sys.argv[2]
for f in sys.argv[3:]:
    c = yaml.safe_load(open(f)); d = c.setdefault("reconstruction", {}); *path, last = k.split(".")
    for p in path:
        d = d.setdefault(p, {})
    d[last] = yaml.safe_load(v); open(f, "w").write(yaml.safe_dump(c, sort_keys=False))
