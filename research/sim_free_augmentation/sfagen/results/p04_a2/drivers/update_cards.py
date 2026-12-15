"""After the ghost audit: rebuild the 18 synthetic/mixed cards (push_p04.py cards reads ghost_check.json) and upload README.md only.
Data files and the v3.0 tag are not touched (v3.0 keeps pointing at the data commit). PUBLISH=1 to write."""
import json, os, subprocess, sys
from pathlib import Path
from huggingface_hub import HfApi
E = Path(__file__).resolve().parent; H = E / "hub"; api = HfApi(); T = dict(repo_type="dataset")
missing = [p.name for p in (E / "run").iterdir() if p.is_dir() and not (p / "ghost_check.json").exists()]
assert not missing, f"ghost audit not finished: {missing}"
subprocess.run([sys.executable, "-B", str(E / "push_p04.py"), "cards"], check=True, capture_output=True)
pub = json.loads((H / "hub_publish.json").read_text())["repos"]
for R in pub:
    if R.endswith("_source_10_p04"):
        continue
    card = H / "cards" / f"{R.split('/')[1]}.md"; assert "pending" not in card.read_text().split("ghost audit")[1][:60], R
    print(R, "| README.md only", flush=True)
    if os.environ.get("PUBLISH") == "1":
        before = {t.name: t.target_commit for t in api.list_repo_refs(R, **T).tags}
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=R, commit_message="card: post-hoc ghost audit result", **T)
        assert {t.name: t.target_commit for t in api.list_repo_refs(R, **T).tags} == before, f"{R}: tags changed"
