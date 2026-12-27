import unittest
from fractions import Fraction as F

from difftau.core import (
    bounce_census, critic_errors, fit_critic, frozen_bounce,
    multi_bounce, saltation_bounce, simulate_height, single_bounce,
    slide_to_stick, stick_to_slip, touchdown_slide,
)


class TestSaltation(unittest.TestCase):
    def test_saltation_formula(self):
        S = saltation_bounce(F(1, 2), F(2), F(-4))
        self.assertEqual(S, ((F(-1, 2), F(0)), (F(3, 4), F(-1, 2))))

    def test_frozen_is_reset_only(self):
        self.assertEqual(frozen_bounce(F(1, 2)),
                         ((F(1), F(0)), (F(0), F(-1, 2))))

    def test_event_time_derivatives(self):
        r = single_bounce(F(2), F(0), F(2), F(1, 2), F(3))
        self.assertEqual(r["v_minus"], F(-4))
        self.assertEqual(r["dtau_dv0"], F(1, 2))
        self.assertEqual(r["dtau_dx0"], F(1, 4))
        self.assertEqual(r["x0"], F(4))

    def test_true_matches_finite_difference(self):
        r = single_bounce(F(2), F(1), F(4), F(3, 4), F(3))
        x0, h = float(r["x0"]), 1e-6
        fd = (simulate_height(x0, 1 + h, 4, 0.75, 3)
              - simulate_height(x0, 1 - h, 4, 0.75, 3)) / (2 * h)
        self.assertAlmostEqual(fd, float(r["J_true"][0][1]), places=6)
        self.assertGreater(abs(fd - float(r["J_frozen"][0][1])), 1.0)

    def test_sign_flip_example(self):
        r = single_bounce(F(2), F(0), F(2), F(1, 2), F(9, 4))
        self.assertLess(r["J_true"][0][1], 0)
        self.assertGreater(r["J_frozen"][0][1], 0)

    def test_horizon_jump(self):
        r = single_bounce(F(2), F(0), F(2), F(1, 2), F(2001, 1000))
        # right limit of dx/dv0 is -e*tau = -1, left limit is tau = 2
        self.assertAlmostEqual(float(r["J_true"][0][1]), -1.0, places=2)
        self.assertAlmostEqual(float(r["J_frozen"][0][1]), 2.0, places=2)

    def test_grazing_blowup(self):
        entries = [saltation_bounce(F(1, 2), F(2), F(-1, 2 ** k))[1][0]
                   for k in range(5)]
        self.assertEqual(entries, [F(3), F(6), F(12), F(24), F(48)])

    def test_census_counts(self):
        c = bounce_census()
        self.assertEqual(c["total"], 900)
        self.assertEqual(c["sign_flip"], 370)
        self.assertEqual(c["rel_gt_1pct"], 784)
        self.assertEqual(c["worst_rel"], F(45))

    def test_no_sign_flip_when_plastic(self):
        # e = 0: dx/dv0 true = frozen? sign flips need restitution
        for tau in (F(1, 2), F(1), F(2)):
            for dt in (F(1, 4), F(1), F(3)):
                r = single_bounce(tau, F(0), F(2), F(0), tau + dt)
                self.assertGreaterEqual(
                    r["J_true"][0][1] * r["J_frozen"][0][1], 0)

    def test_multi_bounce_events(self):
        a = multi_bounce(F(1), F(0), F(2), F(3, 4), F(4), "saltation")
        b = multi_bounce(F(1), F(0), F(2), F(3, 4), F(4), "frozen")
        self.assertEqual(a["events"], 3)
        self.assertEqual(b["J"][0][0], F(1))       # frozen never forgets
        self.assertLess(abs(a["J"][0][0]), F(1, 10))

    def test_zeno_rest_limits(self):
        a = multi_bounce(F(1), F(0), F(2), F(3, 4), F(10), "saltation")
        b = multi_bounce(F(1), F(0), F(2), F(3, 4), F(10), "frozen")
        self.assertIsNone(a["events"])
        self.assertEqual(a["rest_time"], F(7))
        self.assertEqual(a["J"], ((F(0), F(0)), (F(0), F(0))))
        self.assertEqual(b["J"][0], (F(1), F(7, 25)))
        self.assertEqual(simulate_height(1.0, 0.0, 2, 0.75, 10), 0.0)

    def test_bad_parameters_raise(self):
        with self.assertRaises(ValueError):
            single_bounce(F(1), F(5), F(2), F(1, 2), F(2))   # v- > 0
        with self.assertRaises(ValueError):
            multi_bounce(F(1), F(0), F(2), F(1, 2), F(2), "nope")


class TestSliding(unittest.TestCase):
    def test_touchdown_slide_sliding_regime(self):
        r = touchdown_slide(F(1), F(3), F(1), F(2), F(-2))
        self.assertEqual(r["regime"], "sliding")
        self.assertEqual(r["dx_dvy0_true"], F(1, 2))
        self.assertEqual(r["dx_dvy0_frozen"], F(0))
        self.assertEqual(r["dx_dvy0_stick_only"], F(0))

    def test_touchdown_slide_stuck_regime(self):
        r = touchdown_slide(F(1), F(3), F(1), F(5), F(-2))
        self.assertEqual(r["regime"], "stuck")
        self.assertEqual(r["x_T"], F(15, 2))
        self.assertEqual(r["dx_dvy0_true"], F(3, 2))
        self.assertEqual(r["dx_dvx_true"], r["dx_dvx_frozen"])

    def test_slide_to_stick_frozen_exact(self):
        r = slide_to_stick(F(3), F(1, 2), F(2))
        self.assertEqual(r["tau"], F(2))
        self.assertEqual(r["x_final"], F(3))
        self.assertEqual(r["dx_dv0_true"], r["dx_dv0_frozen"])
        self.assertEqual(r["dx_da_true"], r["dx_da_frozen"])

    def test_stick_to_slip_frozen_exact(self):
        r = stick_to_slip(F(0), F(1, 2), F(1), F(4))
        self.assertEqual(r["tau"], F(2))
        self.assertEqual(r["x_T"], F(2, 3))
        self.assertEqual(r["dx_da0_true"], r["dx_da0_frozen"])
        self.assertEqual(r["dx_da0_true"], F(2))


class TestCritic(unittest.TestCase):
    def setUp(self):
        self.samples = [F(i, 2) for i in range(-4, 5)]
        self.grid = [F(i, 4) for i in range(-8, 9)]

    def test_value_only_coefficients(self):
        self.assertEqual(fit_critic(self.samples, F(0)),
                         [F(0), F(5, 12), F(1, 4)])

    def test_gradient_fitting_trades_value_for_gradient(self):
        ve0, ge0 = critic_errors(fit_critic(self.samples, F(0)), self.grid)
        ve1, ge1 = critic_errors(fit_critic(self.samples, F(4)), self.grid)
        self.assertLess(ge1, ge0)        # gradient error improves
        self.assertGreater(ve1, ve0)     # at the cost of value error

    def test_actor_step_direction(self):
        r = single_bounce(F(2), F(0), F(2), F(1, 2), F(9, 4))
        base = simulate_height(float(r["x0"]), 0.0, 2, 0.5, 2.25)
        eta = 0.1
        true_step = simulate_height(
            float(r["x0"]), eta * float(r["J_true"][0][1]), 2, 0.5, 2.25)
        frozen_step = simulate_height(
            float(r["x0"]), eta * float(r["J_frozen"][0][1]), 2, 0.5, 2.25)
        self.assertGreater(true_step, base)
        self.assertLess(frozen_step, base)


if __name__ == "__main__":
    unittest.main()
