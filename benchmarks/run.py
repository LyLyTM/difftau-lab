"""Ten exact tables for difftau-lab.  Run: python3 -m benchmarks.run"""

from fractions import Fraction as F

from difftau.core import (
    bounce_census, critic_errors, fit_critic, multi_bounce,
    saltation_bounce, simulate_height, single_bounce, slide_to_stick,
    stick_to_slip, touchdown_slide,
)


def show(title):
    print(f"\n== {title} ==")


def main():
    show("1. Single bounce: true (saltation) vs frozen event time")
    print("tau=2 v0=0 g=2 T=9/4; derivatives of (x_T, v_T) wrt (x0, v0)")
    for e in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        r = single_bounce(F(2), F(0), F(2), e, F(9, 4))
        print(f"e={float(e):.2f} dx/dx0 true={float(r['J_true'][0][0]):+.4f} "
              f"frozen={float(r['J_frozen'][0][0]):+.4f} | "
              f"dx/dv0 true={float(r['J_true'][0][1]):+.4f} "
              f"frozen={float(r['J_frozen'][0][1]):+.4f} | "
              f"dv/dv0 true={float(r['J_true'][1][1]):+.4f} "
              f"frozen={float(r['J_frozen'][1][1]):+.4f}")

    show("2. Census of frozen-gradient error (900 single bounces)")
    c = bounce_census()
    print(f"total={c['total']} rel.err>1%: {c['rel_gt_1pct']} "
          f"({c['rel_gt_1pct']/c['total']:.1%}), >10%: {c['rel_gt_10pct']}, "
          f"sign flips dx/dv0: {c['sign_flip']} "
          f"({c['sign_flip']/c['total']:.1%}), worst rel.err="
          f"{float(c['worst_rel']):.1f}x")
    for e in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        flips = total = 0
        for tau in (F(1, 2), F(1), F(3, 2), F(2)):
            for v0 in (F(-2), F(-1), F(0), F(1), F(2)):
                for g in (F(2), F(4)):
                    if v0 - g * tau >= 0:
                        continue
                    for dt in (F(1, 4), F(1, 2), F(1), F(2), F(3)):
                        r = single_bounce(tau, v0, g, e, tau + dt)
                        total += 1
                        flips += r["J_true"][0][1] * r["J_frozen"][0][1] < 0
        print(f"e={float(e):.2f}: sign flips {flips}/{total}")

    show("3. Many bounces and Zeno rest (tau0=1 v0=0 g=2 e=3/4, rest t=7)")
    for T in (F(2), F(3), F(4), F(6), F(10)):
        a = multi_bounce(F(1), F(0), F(2), F(3, 4), T, "saltation")
        b = multi_bounce(F(1), F(0), F(2), F(3, 4), T, "frozen")
        print(f"T={float(T):.0f} events={a['events']} "
              f"dx/dx0 true={float(a['J'][0][0]):+.4f} "
              f"frozen={float(b['J'][0][0]):+.4f} | "
              f"dx/dv0 true={float(a['J'][0][1]):+.4f} "
              f"frozen={float(b['J'][0][1]):+.4f}")

    show("4. Derivative jump as horizon crosses the event (tau=2, e=1/2)")
    for T in (F(1999, 1000), F(2001, 1000)):
        if T < 2:
            print(f"T={float(T):.3f} (before) dx/dv0 = T = {float(T):+.4f}")
        else:
            r = single_bounce(F(2), F(0), F(2), F(1, 2), T)
            print(f"T={float(T):.3f} (after)  dx/dv0 true="
                  f"{float(r['J_true'][0][1]):+.4f} frozen="
                  f"{float(r['J_frozen'][0][1]):+.4f}")
    print("left limit +2, right limit -e*tau = -1: jump -(1+e)*tau = -3; "
          "frozen sees no jump")

    show("5. Grazing touchdown: saltation entry -(1+e)g/v- blows up")
    for k in range(6):
        v_minus = F(-1, 2 ** k)
        S = saltation_bounce(F(1, 2), F(2), v_minus)
        print(f"v-={float(v_minus):+.5f} S[1][0]={float(S[1][0]):+.1f} "
              f"dtau/dx0={float(F(-1)/v_minus):+.1f}")

    show("6. Touchdown + sliding friction + stick (tau=1 vx=3 a_fric=1)")
    for T in (F(3, 2), F(2), F(3), F(5)):
        r = touchdown_slide(F(1), F(3), F(1), T, F(-2))
        print(f"T={float(T):.1f} regime={r['regime']:7s} "
              f"dx/dvy0 true={float(r['dx_dvy0_true']):+.4f} "
              f"frozen={float(r['dx_dvy0_frozen']):+.4f} "
              f"stick-only={float(r['dx_dvy0_stick_only']):+.4f} | "
              f"dx/dvx true=frozen={float(r['dx_dvx_true']):+.4f}")

    show("7. Continuous-velocity events: frozen event time is exact")
    ok = total = 0
    for v0 in (F(1), F(2), F(3)):
        for a in (F(0), F(1, 2), F(1)):
            for mu in (F(3, 2), F(2), F(3)):
                r = slide_to_stick(v0, a, mu)
                total += 1
                ok += (r["dx_dv0_true"] == r["dx_dv0_frozen"]
                       and r["dx_da_true"] == r["dx_da_frozen"])
    for a0 in (F(0), F(1, 2)):
        for r_ in (F(1, 2), F(1), F(2)):
            for T in (F(2), F(4)):
                r = stick_to_slip(a0, r_, F(1), T)
                total += 1
                ok += r["dx_da0_true"] == r["dx_da0_frozen"]
    print(f"slide-to-stick + stick-to-slip census: frozen exact "
          f"{ok}/{total} (velocity/acceleration continuous at event)")

    show("8. Actor: following the frozen gradient can decrease return")
    r = single_bounce(F(2), F(0), F(2), F(1, 2), F(9, 4))
    eta = 0.1
    base = simulate_height(float(r["x0"]), 0.0, 2, 0.5, 2.25)
    for name, grad in (("true", r["J_true"][0][1]),
                       ("frozen", r["J_frozen"][0][1])):
        stepped = simulate_height(float(r["x0"]), eta * float(grad),
                                  2, 0.5, 2.25)
        print(f"{name:6s} grad dx/dv0={float(grad):+.4f} "
              f"return {base:.4f} -> {stepped:.4f} "
              f"({stepped - base:+.4f})")

    show("9. Critic: value-only vs value+gradient fitting (kink return)")
    samples = [F(i, 2) for i in range(-4, 5)]
    grid = [F(i, 4) for i in range(-8, 9)]
    for lam in (F(0), F(1, 4), F(1), F(4), F(16), F(64)):
        ve, ge = critic_errors(fit_critic(samples, lam), grid)
        print(f"lambda={float(lam):6.2f} value MSE={float(ve):.5f} "
              f"gradient MSE={float(ge):.5f}")

    show("10. Finite differences confirm saltation, not frozen")
    r = single_bounce(F(2), F(1), F(4), F(3, 4), F(3))
    x0, true, frozen = float(r["x0"]), float(r["J_true"][0][1]), \
        float(r["J_frozen"][0][1])
    for h in (1e-2, 1e-4, 1e-6):
        fd = (simulate_height(x0, 1 + h, 4, 0.75, 3)
              - simulate_height(x0, 1 - h, 4, 0.75, 3)) / (2 * h)
        print(f"h={h:.0e} FD={fd:+.8f} |FD-true|={abs(fd-true):.2e} "
              f"|FD-frozen|={abs(fd-frozen):.4f}")


if __name__ == "__main__":
    main()
