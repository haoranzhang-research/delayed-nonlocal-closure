import unittest

import numpy as np

from nlfield import contagion, neuralfield, ntide
from nlfield.disp import (
    abc, hopf_point, hopf_variance_residue, scalar_characteristic_roots,
)


EXPECTED = {
    "NTIDE": (ntide, 0.8842472551, 0.5442105938, 0.8717591415),
    "NeuralField": (neuralfield, 1.0730576563, 0.6612846429, 0.6910924224),
    "Contagion": (contagion, 0.5932004533, 0.4693916813, 0.5391998925),
}


class ClosureTests(unittest.TestCase):
    def test_hopf_points_and_B_coefficients(self):
        for _, (make, beta_expected, omega_expected, B_expected) in EXPECTED.items():
            hopf = hopf_point(make)
            coefficients = abc(make(hopf["beta1"]), hopf["phi_star"])
            self.assertTrue(np.isclose(hopf["beta1"], beta_expected, atol=2e-8))
            self.assertTrue(np.isclose(hopf["omega"], omega_expected, atol=2e-8))
            self.assertTrue(np.isclose(coefficients["B"], B_expected, atol=2e-8))

    def test_lambert_roots_satisfy_characteristic_equation(self):
        for _, (make, *_rest) in EXPECTED.items():
            hopf = hopf_point(make)
            roots = scalar_characteristic_roots(
                hopf["L0"], hopf["L1"], hopf["tau"]
            )
            residual = roots - hopf["L0"] - hopf["L1"] * np.exp(
                -roots * hopf["tau"]
            )
            self.assertLess(np.nanmax(np.abs(residual)), 1e-8)
            self.assertLess(abs(np.max(roots.real)), 2e-8)

    def test_hopf_variance_residue_positive(self):
        for _, (make, *_rest) in EXPECTED.items():
            result = hopf_variance_residue(make)
            self.assertTrue(np.isfinite(result["C0"]))
            self.assertGreater(result["C0"], 0)

    def test_contagion_has_absorbing_zero_state(self):
        hopf = hopf_point(contagion)
        model = contagion(hopf["beta1"])
        self.assertEqual(model.R01(0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
