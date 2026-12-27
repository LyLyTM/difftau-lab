"""Exact small models of gradients through hard-contact events.

Inspired only by the abstract of DiffTau (arXiv:2612.40433): at touchdown
velocity jumps, at sliding transitions friction jumps, and small state
changes shift event times.  This lab formalises those mechanisms in exact
rational arithmetic (``Fraction``, standard library only):

* a bouncing ball (velocity jump at touchdown, restitution ``e``),
* touchdown followed by sliding friction and sticking,
* sliding-to-stick and stick-to-slip transitions (continuous velocity),
* an actor whose gradient sign can be flipped by freezing event times,
* a critic fitted to values only versus values plus gradients.

The true Jacobian across an event is the saltation matrix

    S = D_reset + (f+ - D_reset f-) grad(h)^T / (grad(h) . f-)

for guard ``h(x) = 0``.  The "frozen event time" approximation used by
time-stepping simulators replaces ``S`` by ``D_reset`` alone.
"""

from fractions import Fraction
import math

F = Fraction

# ---------------------------------------------------------------- matrices
# 2x2 matrices as ((a, b), (c, d)); state is (position, velocity).


def matmul(A, B):
    return (
        (A[0][0] * B[0][0] + A[0][1] * B[1][0],
         A[0][0] * B[0][1] + A[0][1] * B[1][1]),
        (A[1][0] * B[0][0] + A[1][1] * B[1][0],
         A[1][0] * B[0][1] + A[1][1] * B[1][1]),
    )


def flow_jac(dt):
    """Jacobian of free flight / constant acceleration over ``dt``."""
    return ((F(1), dt), (F(0), F(1)))


def saltation_bounce(e, g, v_minus):
    """Saltation matrix for touchdown: guard h=x, reset v -> -e v.

    D_reset = diag(1, -e), f- = (v-, -g), f+ = (-e v-, -g), so
    S = [[-e, 0], [-(1+e) g / v-, -e]].  Note S[0][0] = -e, not 1:
    at a fixed time just after the nominal event, a higher drop has
    already bounced and is *lower* than the nominal trajectory.
    """
    return ((F(-e), F(0)), (-(1 + e) * g / v_minus, F(-e)))


def frozen_bounce(e):
    """Reset Jacobian alone: what freezing the event time amounts to."""
    return ((F(1), F(0)), (F(0), F(-e)))


# ------------------------------------------------------------ bouncing ball


def single_bounce(tau, v0, g, e, T):
    """One touchdown at time ``tau`` (``tau < T``), exact derivatives.

    Parameterising by the event time keeps everything rational: the drop
    height is ``x0 = tau * (g*tau/2 - v0)`` and impact velocity
    ``v- = v0 - g*tau`` (must be negative).  Returns state at horizon
    ``T`` and Jacobians w.r.t. initial state ``(x0, v0)`` under the true
    saltation matrix and under frozen event time.
    """
    v_minus = v0 - g * tau
    if v_minus >= 0:
        raise ValueError("impact velocity must be negative")
    if not 0 < tau < T:
        raise ValueError("need 0 < tau < T")
    x0 = tau * (g * tau / 2 - v0)
    v_plus = -e * v_minus
    dt = T - tau
    x_T = v_plus * dt - g * dt * dt / 2
    v_T = v_plus - g * dt
    J_pre = flow_jac(tau)
    J_true = matmul(flow_jac(dt), matmul(saltation_bounce(e, g, v_minus), J_pre))
    J_frozen = matmul(flow_jac(dt), matmul(frozen_bounce(e), J_pre))
    return {
        "x0": x0, "v_minus": v_minus, "v_plus": v_plus,
        "x_T": x_T, "v_T": v_T,
        "dtau_dv0": -tau / v_minus,      # implicit differentiation of guard
        "dtau_dx0": F(-1) / v_minus,
        "J_true": J_true, "J_frozen": J_frozen,
    }


def multi_bounce(tau0, v0, g, e, T, mode="saltation"):
    """Jacobian at horizon ``T`` through every bounce before ``T``.

    Flight times after a bounce are rational (``2 v+ / g``), so the whole
    event sequence is exact.  ``mode`` is ``"saltation"`` (true) or
    ``"frozen"`` (reset Jacobian only at each event).
    """
    if mode not in ("saltation", "frozen"):
        raise ValueError(mode)
    tau = tau0
    v_minus = v0 - g * tau0
    if v_minus >= 0:
        raise ValueError("impact velocity must be negative")
    J = flow_jac(tau0)
    events = 0
    x_T = v_T = None
    while tau < T:
        events += 1
        S = saltation_bounce(e, g, v_minus) if mode == "saltation" \
            else frozen_bounce(e)
        J = matmul(S, J)
        v_plus = -e * v_minus
        flight = 2 * v_plus / g if v_plus > 0 else F(0)
        if flight and e < 1 and tau + flight / (1 - e) <= T:
            # Zeno accumulation: infinitely many bounces before T and
            # the ball rests, so the true Jacobian limit is zero.  The
            # frozen chain instead keeps dx/dx0 = 1 forever and
            # dx/dv0 -> tau0 - e*flight/(1+e^2): it never learns the
            # ball has stopped.  (This branch can only trigger at the
            # first event, since the rest time is invariant.)
            if mode == "saltation":
                J_lim = ((F(0), F(0)), (F(0), F(0)))
            else:
                J_lim = ((F(1), tau0 - e * flight / (1 + e * e)),
                         (F(0), F(0)))
            return {"J": J_lim, "events": None, "x_T": F(0), "v_T": F(0),
                    "rest_time": tau + flight / (1 - e)}
        if flight == 0 or tau + flight >= T:
            dt = T - tau
            J = matmul(flow_jac(dt), J)
            x_T = v_plus * dt - g * dt * dt / 2
            v_T = v_plus - g * dt
            break
        J = matmul(flow_jac(flight), J)
        tau = tau + flight
        v_minus = -v_plus
    return {"J": J, "events": events, "x_T": x_T, "v_T": v_T}


def simulate_height(x0, v0, g, e, T):
    """Float simulation of the bouncing ball (for finite differences)."""
    x, v, t = float(x0), float(v0), 0.0
    g, e, T = float(g), float(e), float(T)
    while True:
        disc = v * v + 2 * g * x
        tau = (v + math.sqrt(disc)) / g if disc > 0 else 0.0
        if t + tau >= T or tau <= 0:
            dt = T - t
            return x + v * dt - g * dt * dt / 2
        v = -e * (v - g * tau)
        x, t = 0.0, t + tau
        if v < 1e-15:      # Zeno accumulation: ball at rest
            return 0.0


# ------------------------------------------- touchdown, sliding, sticking


def touchdown_slide(tau, vx, a_fric, T, vy_minus):
    """Plastic touchdown at ``tau``, then horizontal sliding friction.

    Before touchdown there is no friction; after it the block decelerates
    at ``a_fric`` until it sticks.  Horizontal position at ``T`` depends
    on the *vertical* initial velocity only through the event time
    ``tau`` -- exactly the dependence a frozen-event-time gradient sets
    to zero.  ``dtau/dvy0 = -tau / vy_minus``.
    """
    if vy_minus >= 0 or vx <= 0 or a_fric <= 0 or not 0 < tau < T:
        raise ValueError("bad parameters")
    dtau_dvy0 = -tau / vy_minus
    stick_tau = tau + vx / a_fric
    if T <= stick_tau:                      # still sliding at horizon
        x_T = vx * T - a_fric * (T - tau) ** 2 / 2
        dx_dvy0 = a_fric * (T - tau) * dtau_dvy0
        dx_dvx = T
        dx_da = -(T - tau) ** 2 / 2
        regime = "sliding"
    else:                                   # stuck before horizon
        x_T = vx * tau + vx * vx / (2 * a_fric)
        dx_dvy0 = vx * dtau_dvy0
        dx_dvx = tau + vx / a_fric
        dx_da = -vx * vx / (2 * a_fric * a_fric)
        regime = "stuck"
    return {
        "x_T": x_T, "regime": regime, "stick_tau": stick_tau,
        "dtau_dvy0": dtau_dvy0,
        # true / differentiate-touchdown-only agree on dx/dvy0;
        # frozen and differentiate-stick-only both give exactly 0.
        "dx_dvy0_true": dx_dvy0, "dx_dvy0_frozen": F(0),
        "dx_dvy0_stick_only": F(0),
        # for vx and a_fric the frozen chain happens to be exact
        "dx_dvx_true": dx_dvx, "dx_dvx_frozen": dx_dvx,
        "dx_da_true": dx_da, "dx_da_frozen": dx_da,
    }


def slide_to_stick(v0, a, mu):
    """Block sliding under force ``a`` against friction ``mu > a``.

    Sticks at ``tau = v0 / (mu - a)``; final position
    ``x = v0^2 / (2 (mu - a))``.  Velocity is continuous at the event
    and the saltation correction vanishes: frozen event time is exact.
    """
    if not mu > a or v0 <= 0:
        raise ValueError("need mu > a and v0 > 0")
    tau = v0 / (mu - a)
    return {
        "tau": tau,
        "x_final": v0 * v0 / (2 * (mu - a)),
        "dx_dv0_true": tau, "dx_dv0_frozen": tau,
        "dx_da_true": tau * tau / 2, "dx_da_frozen": tau * tau / 2,
    }


def stick_to_slip(a0, r, mu, T):
    """Stuck block, force ramps ``a0 + r t`` and crosses ``mu`` at tau.

    Acceleration is continuous at slip onset (it crosses zero net force),
    so the event-time shift contributes nothing at first order:
    ``x_T = r (T - tau)^3 / 6`` and frozen event time is again exact.
    """
    if r <= 0 or a0 >= mu:
        raise ValueError("need r > 0 and a0 < mu")
    tau = (mu - a0) / r
    if tau >= T:
        return {"tau": tau, "x_T": F(0), "dx_da0_true": F(0),
                "dx_da0_frozen": F(0)}
    return {
        "tau": tau,
        "x_T": r * (T - tau) ** 3 / 6,
        "dx_da0_true": (T - tau) ** 2 / 2,
        "dx_da0_frozen": (T - tau) ** 2 / 2,
    }


# ------------------------------------------------------------------- critic


def _solve(A, b):
    """Exact Gaussian elimination for a small square system."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = next(r for r in range(col, n) if M[r][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col] / M[col][col]
                M[r] = [x - factor * y for x, y in zip(M[r], M[col])]
    return [M[i][n] / M[i][i] for i in range(n)]


def critic_value(s):
    """Return with a contact kink: V(s) = max(0, s)^2 / 2."""
    return max(F(0), s) ** 2 / 2


def critic_grad(s):
    return max(F(0), s)


def fit_critic(samples, lam):
    """Quadratic critic fitted to values, plus ``lam``-weighted gradients.

    ``lam = 0`` is value-only fitting.  Returns coefficients of
    ``c0 + c1 s + c2 s^2`` in exact arithmetic.
    """
    rows, rhs, weights = [], [], []
    for s in samples:
        rows.append([F(1), s, s * s])
        rhs.append(critic_value(s))
        weights.append(F(1))
        if lam:
            rows.append([F(0), F(1), 2 * s])
            rhs.append(critic_grad(s))
            weights.append(lam)
    A = [[sum(w * r[i] * r[j] for r, w in zip(rows, weights))
          for j in range(3)] for i in range(3)]
    b = [sum(w * r[i] * y for r, w, y in zip(rows, weights, rhs))
         for i in range(3)]
    return _solve(A, b)


def critic_errors(coef, grid):
    """Mean squared value / gradient error of a critic on ``grid``."""
    ve = sum((coef[0] + coef[1] * s + coef[2] * s * s
              - critic_value(s)) ** 2 for s in grid) / len(grid)
    ge = sum((coef[1] + 2 * coef[2] * s - critic_grad(s)) ** 2
             for s in grid) / len(grid)
    return ve, ge


# ------------------------------------------------------------------ census


def bounce_census():
    """Grid census of single-bounce frozen-gradient error (exact)."""
    total = rel_gt_1 = rel_gt_10 = sign_flip = 0
    worst_rel = F(0)
    for tau in (F(1, 2), F(1), F(3, 2), F(2)):
        for v0 in (F(-2), F(-1), F(0), F(1), F(2)):
            for g in (F(2), F(4)):
                if v0 - g * tau >= 0:
                    continue
                for e in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
                    for dt in (F(1, 4), F(1, 2), F(1), F(2), F(3)):
                        r = single_bounce(tau, v0, g, e, tau + dt)
                        true = r["J_true"][0][1]     # dx_T / dv0
                        frozen = r["J_frozen"][0][1]
                        total += 1
                        if true * frozen < 0:
                            sign_flip += 1
                        if true != 0:
                            rel = abs(frozen - true) / abs(true)
                            worst_rel = max(worst_rel, rel)
                            rel_gt_1 += rel > F(1, 100)
                            rel_gt_10 += rel > F(1, 10)
    return {"total": total, "rel_gt_1pct": rel_gt_1,
            "rel_gt_10pct": rel_gt_10, "sign_flip": sign_flip,
            "worst_rel": worst_rel}
