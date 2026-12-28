"""Residual RL on a frozen GR00T at the robot. One command per round: the robot drives, you say how each run ended, it learns.

    python -m lerobot_robot_openarm_umeow.residual_run --policy=<GR00T> --episodes=10 <robot flags>
    python -m lerobot_robot_openarm_umeow.residual_run --policy=<GR00T> --compare=60 <robot flags>
    python -m lerobot_robot_openarm_umeow.residual_run --policy=<GR00T> --report

--policy (or --pretrained_name_or_path): the trained GR00T, a Hub repo or a folder. A correction fits only the GR00T it was trained
with, so each model has its own folder <dir> with its own rounds: outputs/residual/<model name>, or --dir. A new model is prepared
first, about 11 minutes for 55 demonstrations, from the dataset it was trained on (its train_config.json, or --demos).

<robot flags> are robot_client.py's: --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1
--robot.cameras="{...}". The prompt, RTC and the rest are set here; a flag you give wins.

--episodes=N, a training round:
  1. the policy server starts in the background with the newest correction (<dir>/server.log);
  2. N runs in this terminal. Watch the insertion. Hands off while it goes well: a run counts as failed up to the moment you step
     in. When the battery sits wrong or GR00T pushes too weakly, press and hold the right grip of the Quest and do it with the
     right hand (takeover.py); let go when it is right. Do it while the hands are still together: in the recorded runs GR00T pulled
     away about 5 s after its gripper opened (1.7 to 12.5 s), and beyond 15 cm the grip does nothing. Then press
         1 (Quest A)  flat in the slot      2 (Quest B)  in the slot, not flat      3 (Quest X)  never in the slot
     which ends the run. The next one does not start without it. Press 1 only when it stayed in;
  3. the server stops and the correction learns from all rounds so far (residual_train.py), about 1 minute per run.
  The same command again is the next round. Every round's correction is kept: <dir>/actor_<runs>_episodes.pt.
--compare=N, the fair test: N runs without help, half with GR00T alone and half with the correction, in random order within
  each pair. Which was which is shown when all are done. N is fixed when it starts; stopped early, the same command goes on.
--fresh with --episodes: start over, for example after wrong labels. Everything learned and recorded so far moves to
  <dir>/old_<date>_<time>, nothing is deleted; the preparation runs again, about 2 minutes, then the round starts.
--report: the results so far and the charts, no robot.

A round recorded but not learned from (training interrupted) is learned from first. Everything is in <dir>, nothing is uploaded.
"""
import argparse
import fcntl
import json
import math
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from .episode_keys import LABELS
from .eval_recording import EVAL_JSON

SERVER = ["--host=127.0.0.1", "--rtc=true", "--rtc_execution_horizon=8", "--rtc_max_guidance_weight=10.0",
          "--rtc_prefix_attention_schedule=EXP"]  # the README's for GR00T N1.7
CLIENT = {"policy_type": "groot", "policy_device": "cuda", "actions_per_chunk": "16", "chunk_size_threshold": "0.5",
          "aggregate_fn_name": "latest_only", "fps": "30", "episode_time_s": "40", "reset_time_s": "15"}
FLAT, NOT_FLAT, NEVER = LABELS.values()


def policy_file(policy: str, name: str) -> dict | None:
    """One of the policy's json files, from its folder or the Hub; None if it has no such file."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, HFValidationError, RepositoryNotFoundError

    path = Path(policy) / name
    if not Path(policy).is_dir():
        try:
            path = Path(hf_hub_download(policy, name))
        except EntryNotFoundError:  # also: not in the cache and no internet
            return None
        except (RepositoryNotFoundError, HFValidationError) as e:
            raise SystemExit(f"[residual] no such policy: {policy} ({type(e).__name__})") from None
    return json.loads(path.read_text()) if path.exists() else None


def saved_run(directory: Path, policy: str | None = None, demos: str | None = None) -> dict:
    """What <dir> was started with; a new <dir> is prepared for `policy` first."""
    import torch

    path = directory / "learner.pt"
    if not path.exists():
        if not policy:
            raise SystemExit(f"[residual] {directory} is new: say which GR00T it is for, --policy=<Hub repo or folder>.")
        config = policy_file(policy, "config.json")
        if config is None:
            raise SystemExit(f"[residual] cannot read config.json of {policy}: no such file, or no internet.")
        if config.get("type") != "groot" or not config.get("use_relative_actions"):
            raise SystemExit(f"[residual] {policy} is not a GR00T with relative actions (config.json); the correction needs one.")
        demos = demos or ((policy_file(policy, "train_config.json") or {}).get("dataset") or {}).get("repo_id")
        if not demos:
            raise SystemExit(f"[residual] {policy} does not say what it was trained on. Give its dataset: --demos=<dataset repo>.")
        known = (directory / "cache" / (demos.replace("/", "--") + ".npz")).exists()
        print(f"[residual] preparing {directory} for {policy} from {demos}: about "
              + ("2 minutes" if known else "11 minutes for 55 demonstrations, once") + "; the arms do not move.", flush=True)
        if not learn(directory, f"--policy={policy}", f"--demos={demos}"):
            raise SystemExit(f"[residual] could not prepare {directory}: see above.")
    run = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["run"]
    for name, asked in (("policy", policy), ("demos", demos)):
        if asked and asked != run[name]:
            raise SystemExit(f"[residual] {directory} belongs to {run[name]}, not to {asked}. Leave out --dir, or give another one.")
    return run


def outcomes(folder: Path) -> list[dict]:
    """The labelled episodes of one recorded round or comparison."""
    path = folder / EVAL_JSON
    return [e for e in json.loads(path.read_text())["episodes"] if e.get("label")] if path.exists() else []


def listening(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def drive(directory: Path, port: int, client_flags: list[str]) -> int:
    """The policy server in the background, the robot client in this terminal. The client's exit code."""
    if listening(port):
        raise SystemExit(f"port {port} is taken: a policy server is already running. Stop it first, or give --port.")
    with open(directory / "server.log", "a") as log:
        server = subprocess.Popen(
            [sys.executable, "-u", "-m", "lerobot_robot_openarm_umeow.policy_server", *SERVER, f"--port={port}",
             f"--residual={directory}"], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    before = signal.getsignal(signal.SIGINT)
    try:
        start = time.monotonic()
        while not listening(port):
            if server.poll() is not None or time.monotonic() - start > 120:
                raise SystemExit(f"the policy server did not start: see {directory / 'server.log'}")
            time.sleep(0.2)
        # Ctrl-C now belongs to the client: it brings the arm home first. Left to Python, waiting for it would end by killing it.
        signal.signal(signal.SIGINT, lambda *_: None)
        return subprocess.call([sys.executable, "-u", "-m", "lerobot_robot_openarm_umeow.robot_client",
                                f"--server_address=127.0.0.1:{port}", *client_flags])
    except KeyboardInterrupt:
        raise SystemExit("\n[residual] stopped before the robot started.") from None
    finally:
        signal.signal(signal.SIGINT, lambda *_: None)
        server.terminate()
        try:
            server.wait(20)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
        signal.signal(signal.SIGINT, before)


def set_aside(directory: Path) -> Path:
    """All that came from the robot, and what was learned from it, into a folder of its own. The demonstrations' cache stays."""
    old = directory / time.strftime("old_%Y%m%d_%H%M%S")
    (old / "cache").mkdir(parents=True)
    names = ["rounds", "compare", "rounds.png", "training.log", "server.log", *(f"cache/{f.name}" for f in (directory / "cache").glob("local--*")),
             *(f.name for f in directory.glob("actor*.pt")), "learner.pt"]  # last: stopped before it, --fresh can simply run again
    for name in names:
        if (directory / name).exists():
            (directory / name).rename(old / name)
    return old


def learn(directory: Path, *flags: str) -> bool:
    """residual_train.py; its output also goes to <dir>/training.log."""
    command = [sys.executable, "-u", "-m", "lerobot_robot_openarm_umeow.residual_train", f"--dir={directory}", *flags]
    with open(directory / "training.log", "a") as log, \
            subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        for line in p.stdout:
            print(line, end="", flush=True)
            log.write(line)
    return p.returncode == 0


def train(directory: Path, folder: Path) -> bool:
    """Learn from one recorded round."""
    print(f"\n[residual] learning from {folder} ...", flush=True)
    return learn(directory, f"--add=local/{folder.name}", f"--root={folder}")


def wilson(k: int, n: int) -> tuple[float, float]:
    """95 % interval of a success rate."""
    z, p = 1.96, k / n
    middle, half = p + z * z / 2 / n, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def _axes(title: str, width: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#c2c2c2", "text.color": "#191919",
                         "xtick.color": "#191919", "ytick.color": "#666666", "axes.labelcolor": "#666666"})
    fig, ax = plt.subplots(figsize=(width, 4.4), layout="constrained")
    ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=26)
    ax.grid(axis="y", color="#e7e7e7", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)
    return fig, ax


def report_rounds(directory: Path) -> None:
    rounds = [(f.name.removeprefix("eval_"), o) for f in sorted((directory / "rounds").glob("eval_round*")) if (o := outcomes(f))]
    if not rounds:
        return
    kinds = {"flat, without help": ("#257de0", lambda e: e["label"] == FLAT and not e["held"]),
             "flat, with your help": ("#f47230", lambda e: e["label"] == FLAT and bool(e["held"])),
             "in the slot, not flat": ("#00b894", lambda e: e["label"] == NOT_FLAT),
             "never in the slot": ("#c2c2c2", lambda e: e["label"] == NEVER)}
    print("\nTraining rounds (runs)\n" + " " * 12 + "".join(f"{k:>24}" for k in kinds))
    fig, ax = _axes("How the training runs ended", 3.2 + 1.1 * len(rounds))
    for i, (name, runs) in enumerate(rounds):
        counts, bottom = [sum(map(test, runs)) for _, test in kinds.values()], 0
        print(f"{name:12}" + "".join(f"{f'{c} of {len(runs)}':>24}" for c in counts))
        for count, (color, _) in zip(counts, kinds.values()):
            if count:
                ax.bar(i, count, bottom=bottom, width=0.55, color=color, edgecolor="white", lw=2)
                ax.text(i, bottom + count / 2, count, ha="center", va="center", color="#191919" if color == "#c2c2c2" else "white")
            bottom += count
    for name, (color, _) in kinds.items():
        ax.bar(0, 0, color=color, label=name)
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 0.99), borderaxespad=0, fontsize=9.5)
    ax.set_title(ax.get_title("left"), loc="left", weight="bold", fontsize=13, pad=44)
    ax.set_xticks(range(len(rounds)), [name for name, _ in rounds])
    ax.set_ylabel("runs")
    fig.savefig(directory / "rounds.png", dpi=150, facecolor="white")
    print(f"chart: {directory / 'rounds.png'}", flush=True)


def report_comparison(folder: Path) -> None:
    from scipy.stats import fisher_exact

    planned, runs = json.loads(folder.with_suffix(".json").read_text())["episodes"], outcomes(folder)
    if len(runs) < planned:
        print(f"\nComparison {folder.name}: {len(runs)} of {planned} runs done. The result is shown when all are done.", flush=True)
        return
    arms = {"GR00T alone": ("#257de0", [e for e in runs if e["mode"] == "off"]),
            "with the correction": ("#f47230", [e for e in runs if e["mode"] == "on"])}
    questions = {"flat in the slot": (lambda e: True, lambda e: e["label"] == FLAT),
                 "reached the slot": (lambda e: True, lambda e: e["label"] != NEVER),
                 "flat, once in the slot": (lambda e: e["label"] != NEVER, lambda e: e["label"] == FLAT)}
    print(f"\nComparison {folder.name}: {planned} runs, no help, order random and hidden")
    fig, ax = _axes("GR00T alone and with the learned correction", 8.4)
    for i, (question, (counts, good)) in enumerate(questions.items()):
        table = []
        for j, (name, (color, all_runs)) in enumerate(arms.items()):
            n, k = sum(map(counts, all_runs)), sum(1 for e in all_runs if counts(e) and good(e))
            table.append([k, n - k])
            low, high = wilson(k, n) if n else (0, 1)
            print(f"  {question:24}{name:22}{k:3} of {n:3}" + (f"  {k / n:4.0%}  (95 %: {low:.0%} to {high:.0%})" if n else ""))
            x, rate = i + (j - 0.5) * 0.36, k / n if n else 0
            ax.bar(x, 100 * rate, width=0.32, color=color, label=name if i == 0 else None)
            ax.errorbar(x, 100 * rate, [[100 * max(rate - low, 0)], [100 * max(high - rate, 0)]], color="#191919", lw=1.2, capsize=4)
            ax.text(x, 100 * high + 2, f"{k} of {n}", ha="center", color="#191919", fontsize=10)
        print(f"  {'':24}chance of a difference this large if there were none: {fisher_exact(table)[1]:.3f}")
    ax.set(ylim=(0, 112), yticks=range(0, 101, 20))
    ax.set_xticks(range(len(questions)), questions)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 0.99), borderaxespad=0)
    fig.savefig(directory_chart := folder.with_suffix(".png"), dpi=150, facecolor="white")
    print(f"chart (line = 95 % range): {directory_chart}", flush=True)


def report(directory: Path) -> None:
    report_rounds(directory)
    comparisons = sorted((directory / "compare").glob("eval_*/"))
    for folder in comparisons:
        report_comparison(folder)
    if not comparisons and not (directory / "rounds").exists():
        print(f"[residual] nothing recorded at the robot yet in {directory}.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    p.add_argument("--policy", "--pretrained_name_or_path", help="the trained GR00T: Hub repo or folder")
    p.add_argument("--dir", type=Path, help="default outputs/residual/<model name>")
    p.add_argument("--demos", help="the dataset it was trained on, if its train_config.json does not say")
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--episodes", type=int, help="runs in this training round")
    what.add_argument("--compare", type=int, help="runs of the comparison, both kinds together")
    what.add_argument("--report", action="store_true")
    p.add_argument("--fresh", action="store_true", help="start over; the old rounds are kept in <dir>/old_<date>_<time>")
    p.add_argument("--takeover_port", type=int, default=5006, help="where the Quest sends to; 0 = nobody helps")
    p.add_argument("--port", type=int, default=8080, help="of the policy server")
    a, robot_flags = p.parse_known_args()
    if a.fresh and not a.episodes:
        p.error("--fresh goes with --episodes")
    if not (a.policy or a.dir):
        p.error("which GR00T? --policy=<Hub repo or folder>")
    a.dir = a.dir or Path("outputs/residual") / Path(a.policy).name
    if a.report:
        return report(a.dir)
    if a.compare and a.compare % 2:
        p.error("--compare needs an even number: half of the runs are GR00T alone")
    if min(a.episodes or a.compare or 0, 1) < 1:
        p.error("at least one run")
    directory = a.dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    lock = open(directory / "lock", "w")  # held until this program ends
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"[residual] another residual_run is already using {directory}.") from None
    run = saved_run(directory, a.policy, a.demos)
    if a.fresh and (run["robot"] or (directory / "rounds").exists()):
        print(f"[residual] starting over; the old rounds are in {set_aside(directory)}", flush=True)
        run = saved_run(directory, run["policy"], run["demos"])
    print(f"[residual] GR00T: {run['policy']}\n[residual] prompt: {run['task']}\n[residual] its correction: {directory},"
          f" {len(run['robot'])} rounds learned", flush=True)
    given = {f.partition("=")[0].removeprefix("--") for f in robot_flags}
    flags = [f"--{k}={v}" for k, v in {**CLIENT, "pretrained_name_or_path": run["policy"], "task": run["task"]}.items()
             if k not in given] + robot_flags + ["--push_to_hub=false"]
    learned = {r["dataset"] for r in run["robot"]}
    rounds = directory / "rounds"
    for folder in sorted(rounds.glob("eval_round*")):
        if f"local/{folder.name}" not in learned and outcomes(folder) and not train(directory, folder):
            raise SystemExit(f"[residual] could not learn from {folder}: see above. Move it away to go on without it.")

    if a.compare:
        runs = max((int(f.stem.split("_")[1]) for f in directory.glob("actor_*_episodes.pt")), default=0)
        folder = directory / "compare" / f"eval_after_{runs:03d}_runs"  # another correction = another comparison
        plan = folder.with_suffix(".json")
        plan.parent.mkdir(exist_ok=True)
        if plan.exists() and (planned := json.loads(plan.read_text())["episodes"]) != a.compare:
            raise SystemExit(f"[residual] this comparison was fixed at {planned} runs when it started; go on with --compare={planned}.")
        plan.write_text(json.dumps({"episodes": a.compare}) + "\n")
        done = len(outcomes(folder))
        if done < a.compare:
            drive(directory, a.port, [*flags, "--residual=compare", f"--num_episodes={a.compare - done}", "--resume=true",
                                      f"--record_repo_id=local/{folder.name}", f"--record_root={folder}"])
        return report_comparison(folder)

    number = 1 + max((int(f.name.removeprefix("eval_round")) for f in rounds.glob("eval_round*")), default=0)
    folder = rounds / f"eval_round{number:02d}"
    help_flags = [f"--takeover_port={a.takeover_port}"] if a.takeover_port else []
    drive(directory, a.port, [*flags, "--residual=explore", *help_flags, f"--num_episodes={a.episodes}",
                              f"--record_repo_id=local/{folder.name}", f"--record_root={folder}"])
    if not outcomes(folder):
        raise SystemExit("[residual] no labelled run in this round: nothing to learn from.")
    if train(directory, folder):
        report_rounds(directory)
        print("\n[residual] the same command again is the next round; --compare=60 instead of --episodes tests the correction.", flush=True)


if __name__ == "__main__":
    main()
