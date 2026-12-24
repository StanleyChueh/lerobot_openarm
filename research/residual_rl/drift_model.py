"""One-joint model of a constant residual on a relative-action VLA: does the correction hold, fade or run away?

The base approaches at 0.08 rad/s (about 40 mm/s at the hand), stops, and then meets contact. Each chunk's target is
(state it was sent) + (its own planned motion). A twin arm without residual gives the reference, so the number printed is
the commanded offset the residual really causes. Wanted: r. Run: python drift_model.py
"""
from pathlib import Path

import numpy as np

LAG, EVERY, DELAY, T = 3.0, 5, 3, 300            # ticks at 30 Hz: tracking lag, chunk period, observation age, length
ON, STOP, CONTACT = 30, 75, 120                  # residual switches on while moving; hand stops; contact starts
V, E0 = 0.08 / 30, 0.02                          # approach speed per tick; steady shortfall (friction, gravity)


def arm(mode, r, alpha, gain, start=ON, cap=None, bias=0.0):
    """start: tick the residual begins (ON = while approaching, 150 = while already pressing). cap: fallback, the most the
    summed corrections may reach. bias: error of the fitted usual gap, a number or one value per tick. gain: how much of a
    state change the VLA carries into its target (1 = fully relative)."""
    bias = np.broadcast_to(bias, T)
    q, plan = 0.0, 0.0
    sent, res, meas = [E0] * 20, [0.0] * 20, [0.0] * 20
    ref, base, wall, out, total = 0.0, E0, None, [], 0.0
    for t in range(T):
        moving = t < STOP
        plan += V if moving else 0.0             # the undisturbed path the VLA is trying to follow
        on = t >= ON
        want = r * min(1.0, max(t - start, 0) / 9) if on else 0.0
        if t == ON:
            ref = sent[-1] - meas[-1]            # shortfall seen at switch-on, which includes motion lag
        if t % EVERY == 0:
            qo, ro, err = meas[-DELAY], res[-DELAY], sent[-DELAY] - meas[-DELAY]
            if mode == "true state":
                done = 0.0
            elif mode == "full":
                done = ro
            else:
                if mode == "gap at switch-on":
                    expect = ref
                elif mode == "gap minus lag":    # steady shortfall plus lag x commanded speed over the last 5 ticks
                    expect = E0 - bias[max(t - DELAY, 0)] + LAG * (sent[-DELAY] - sent[-DELAY - 5]) / 5
                missing = np.clip((err - expect) * np.sign(ro or 1), 0, abs(ro))
                done = ro - np.sign(ro or 1) * missing
            state = qo - done
            base_ref = plan + E0                 # what an undisturbed VLA would command now
            dev = state - (plan - (LAG * V if moving else 0.0))   # how far the sent state is off the undisturbed one
            base = base_ref + gain * dev
        base += V if moving and t % EVERY else 0.0
        if cap is not None:                      # fallback: every chunk adds the residual again, so limit the sum
            total += want if t % EVERY == 0 else 0.0
            want = want if abs(total) <= cap else 0.0
        cmd = base + want
        if t == CONTACT:
            wall = q
        free = cmd - E0
        goal = free if t < CONTACT else wall + alpha * (free - wall)
        q += (goal - q) / LAG
        sent.append(cmd); res.append(want); meas.append(q); out.append(cmd)
    return np.array(out)


if __name__ == "__main__":
    print("commanded offset / wanted offset 5 s after it starts.  1.00 = holds, 0 = fades, large = runs away")
    print("columns: contact alpha 1 (free), 0.5, 0 (blocked);  + along the approach, - against it")
    for title, start in (("correction starts while approaching", ON), ("correction starts while already pressing", 150)):
        print(title)
        for gain in (1.0, 0.6):
            for mode in ("true state", "full", "gap at switch-on", "gap minus lag"):
                row = [f"{sg}a{a:g} {((arm(mode, r, a, gain, start) - arm(mode, 0.0, a, gain, start)) / r)[start + 149 if start > ON else -1]:6.2f}"
                       for sg, r in (("+", 0.02), ("-", -0.02)) for a in (1.0, 0.5, 0.0)]
                print(f"  gain {gain} {mode:17}", "  ".join(row))
    left = np.load(Path(__file__).with_name("gap_leftover.npz"))["leftover"]      # held-out demos x ticks x 7 joints
    left = left.transpose(0, 2, 1).reshape(-1, T)[::3]
    print(f"with the real fitting error of {len(left)} held-out joint traces; share of cases between 0.6 and 1.2, and 5-95 % range")

    def cases(mode, r, gain, bias, cap=None):
        return [((arm(mode, x, a, gain, st, cap, bias) - arm(mode, 0.0, a, gain, st, cap, bias)) / x)[st + 149]
                for x in (r, -r) for a in (1.0, 0.5, 0.0) for st in (ON, 150)]

    for gain in (1.0, 0.8, 0.6, 0.4):
        for r in (0.02, 0.05, 0.10):
            v = np.concatenate([cases("gap minus lag", r, gain, b) for b in left])
            f = np.array(cases("true state", r, gain, 0.0, cap=0.10))
            print(f"  gain {gain}  correction {r:.2f} rad   chosen {np.mean((v > .6) & (v < 1.2)):4.0%}  {np.percentile(v, 5):5.2f} to"
                  f" {np.percentile(v, 95):5.2f}   fallback (sum limited to 0.10) {np.mean((f > .6) & (f < 1.2)):4.0%}  {f.min():5.2f} to {f.max():5.2f}")
