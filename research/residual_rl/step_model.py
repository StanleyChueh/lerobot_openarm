"""One hand axis, in mm: the correction as a STEP that a state-following VLA keeps, instead of an offset that must be held.

The battery GR00T adds the motion it plans from the images to the joints it is sent (STATE_GAIN.md: gain 1.0). So a push that
the arm carries out is inherited by the next chunk. Here nothing is subtracted from the state: command = VLA + u, and u is
chosen again 10 times a second from what is seen. Free hand: u works like a speed. Blocked hand: u works like a push.
"subtract" is the design of 12-24 (carried-out part taken off the sent state), kept here for the comparison.
Chunk period, delay and lag are the measured ones; the tracking error is a real one. Run: python step_model.py
"""
from pathlib import Path

import numpy as np

T, EVERY, DELAY, LAG = 300, 6, 3, 2.5            # ticks at 30 Hz: length, chunk period (0.21 s), latency (0.09 s), tracking lag
E0, V, STOP = 5.0, 40 / 30, 45                   # usual gap mm; approach speed mm per tick; the hand stops here
ON, WALL = 30, 120                               # correction may start; a blocked hand meets contact here
MM_PER_RAD = 400                                 # hand movement per joint movement, to use the joint error traces
LEFT = np.load(Path(__file__).with_name("gap_leftover.npz"))["leftover"].transpose(0, 2, 1).reshape(-1, T)[::5] * MM_PER_RAD


PATH = np.minimum(np.arange(T + 20), STOP) * V     # what the VLA wants
CMD = PATH + E0 + LAG * V * (np.arange(T + 20) < STOP)
REF = [0.0]                                        # where an undisturbed arm is on that path
for c in CMD:
    REF.append(REF[-1] + (c - E0 - REF[-1]) / LAG)
REF = np.array(REF)
SHARE = 0.158                                      # part of u a free hand keeps per tick at state gain 1 (part B: 7.1 / 45)


def run(correct, gain=1.0, sees=0.0, blocked=False, left=None, seed=0, subtract=False, total=np.inf):
    """correct(t, seen position minus the VLA's own path) -> u. gain: how far the VLA's target follows the sent state.
    sees: share of an offset the VLA itself steers back per chunk, because it sees it.
    subtract: the design of 12-24, u is an offset and the part the arm carried out is is taken off the sent state.
    total: limit on the counted movement, SHARE x u summed over the ticks. Returns hand offset, u, push (mm)."""
    rng, left = np.random.default_rng(seed), np.zeros(T) if left is None else left
    q, u, wall, count = 0.0, 0.0, np.inf, 0.0
    qs, us, push, sent = [0.0] * 20, [0.0] * 20, [], [E0] * 20
    for t in range(T):
        if t % EVERY == 0:
            off = qs[-DELAY] - REF[max(t - DELAY + 1, 0)]
            missing = sent[-DELAY] - qs[-DELAY] - E0 - LAG * V * (t - DELAY < STOP)      # gap that normal motion does not explain
            sign = np.sign(us[-DELAY]) or 1.0
            done = us[-DELAY] - sign * np.clip(sign * missing, 0, abs(us[-DELAY])) if subtract else 0.0
            carried = gain * (off - done) - sees * off                   # offset the new chunk starts from
        base = CMD[t] + carried
        if t % 3 == 0 and t >= ON:
            want = correct(t, qs[-DELAY] - REF[t - DELAY + 1] + rng.normal(0, 0.5))
        u += np.clip((want if t >= ON else 0.0) - u, -1.0, 1.0)      # 30 mm/s
        u = np.clip(u, (-total - count) / SHARE, (total - count) / SHARE)
        count += SHARE * u
        if blocked and t == WALL:
            wall = q
        goal = base + u - E0 - left[t]
        q = min(q + (goal - q) / LAG, wall)
        qs.append(q); us.append(u); sent.append(base + u); push.append(base + u - E0 - q)
    return np.array(qs[20:]) - REF[1:T + 1], np.array(us[20:]), np.array(push)


if __name__ == "__main__":
    D = 5.0
    gains = [(p, i) for p in (0, .2, .4, .7, 1.0) for i in (0, .05, .1, .2, .4) if p or i]

    def steer(p, i, cap, bias=0.0):                                  # stands in for a trained residual that sees the error
        held = [0.0]

        def f(t, off):
            held[0] = np.clip(held[0] + i * (D - off - bias), -cap, cap)
            return np.clip(p * (D - off - bias) + held[0], -cap, cap)
        return f

    def miss(p, i, cap, traces, bias=0.0, **kw):                               # mean distance from the right place, 3 to 5 s after the start
        return [abs(D - run(steer(p, i, cap, bias), left=x, seed=n, **kw)[0][120:180]).mean() for n, x in enumerate(traces)]

    print(f"A. the right place is {D:g} mm beside the VLA's path. Distance from it 3-5 s after the start, mm: median (95 %)")
    print("   same steering and the same 7 mm limit for both, tuned on half of the error traces, scored on the other half")
    for name, tune, score in (("smooth arm", [None] * 3, [None] * 3), ("real tracking errors of the demos", LEFT[::2], LEFT[1::2])):
        print("  ", name)
        for gain in (1.0, 0.6, 0.0):
            for sees in (0.0, 0.1, 0.3):
                cell = []
                for kw in (dict(subtract=True), dict(), dict(total=10.0)):
                    kw |= dict(gain=gain, sees=sees)
                    p, i = min(gains, key=lambda g: np.median(miss(*g, 7.0, tune, **kw)))
                    r = miss(p, i, 7.0, score, **kw)
                    cell.append(f"{np.median(r):4.1f} ({np.percentile(r, 95):4.1f})")
                print(f"     state gain {gain:.1f}, VLA steers back {sees:3.0%} per chunk:  subtract {cell[0]}   true state {cell[1]}   true state, total limit 10 mm {cell[2]}")
    print("   true state, state gain 1.0, real tracking errors, when the residual sees the place wrongly or reacts at half strength")
    for sees in (0.0, 0.1, 0.3):
        p, i = min(gains, key=lambda g: np.median(miss(*g, 7.0, LEFT[::2], sees=sees)))
        cell = []
        for bias, k in ((0, 1), (1, 1), (2, 1), (0, .5), (2, .5)):
            r = [m for b in {bias, -bias} for m in miss(p * k, i * k, 7.0, LEFT[1::2], b, sees=sees)]
            cell.append(f"{bias} mm wrong{', half strength' if k < 1 else ''} {np.median(r):.1f} ({np.percentile(r, 95):.1f})")
        print(f"     VLA steers back {sees:3.0%}:  " + "   ".join(cell))
    print("B. a push of 3 mm for 0.5 s, then let go. Offset it caused at the end of the push and 3 s later, mm")
    for sees in (0.0, 0.1, 0.3):
        off = run(lambda t, o: 3.0 * (150 <= t < 165), sees=sees)[0]
        print(f"   VLA steers back {sees:.0%} per chunk:  {off[168]:4.1f}  {off[258]:4.1f}")
    print("C. pressing against a blocked hand with a constant 3 mm. Extra push that arrives, mm (3.0 = all of it), after 1, 2 and 4 s")
    for gain in (1.0, 0.0):
        with_u, without = (run(lambda t, o: c * (t >= 150), gain, blocked=True)[2] for c in (3.0, 0.0))
        print(f"   state gain {gain:.1f}: ", (with_u - without)[[180, 210, 270]].round(2))
    print("D. noise only, no aim: 1 mm random each decision. Spread of the hand after 1, 3 and 8 s, mm")
    rng = np.random.default_rng(0)
    walk = np.array([run(lambda t, o: rng.normal(0, 1.0))[0][[60, 120, 270]] for _ in range(200)])
    print("  ", walk.std(0).round(2))
    print("E. a residual that is always 0.3 mm wrong: hand offset after 1, 3 and 8 s, mm")
    for sees in (0.0, 0.1, 0.3):
        print(f"   VLA steers back {sees:.0%} per chunk: ", run(lambda t, o: 0.3, sees=sees)[0][[60, 120, 270]].round(1))
    print("F. worst case, always the full 7 mm in one direction: largest hand offset in 9 s, mm, without and with a total limit of 10 mm")
    for gain in (1.0, 0.6, 0.0):
        print(f"   state gain {gain:.1f}: ", [round(float(run(lambda t, o: 7.0, gain, total=x)[0].max()), 1) for x in (np.inf, 10.0)])
