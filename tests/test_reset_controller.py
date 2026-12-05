"""
Unit tests for Step-Aware ReSET Drift Controller.
"""

import unittest
import torch
from quanta_decode.controllers.entropy_tracker import DeliberationEntropyTracker
from quanta_decode.controllers.reset_drift_controller import ReSETDriftController


class TestReSETController(unittest.TestCase):
    def test_token_ids_can_be_the_only_boundaries(self):
        controller = ReSETDriftController(boundary_token_ids={19}, boundary_strings=[])
        self.assertFalse(controller.is_boundary(token_id=8, token_str="\n"))
        self.assertTrue(controller.is_boundary(token_id=19, token_str="word"))

    def test_entropy_tracker_constant_time(self):
        """Verify entropy calculation and reset."""
        tracker = DeliberationEntropyTracker()
        probs1 = torch.tensor([0.7, 0.2, 0.1])
        h1 = tracker.update(probs1)

        self.assertGreater(h1, 0.0)
        self.assertEqual(tracker.step_token_count, 1)

        probs2 = torch.tensor([0.9, 0.05, 0.05])
        h2 = tracker.update(probs2)
        self.assertLess(h2, h1) # More confident => lower entropy
        self.assertEqual(tracker.step_token_count, 2)

        step_mean = tracker.reset_step()
        self.assertAlmostEqual(step_mean, (h1 + h2) / 2.0, places=5)
        self.assertEqual(tracker.step_token_count, 0)

    def test_reset_drift_temperature_cooling(self):
        """Verify that high-entropy drift causes temperature cooling."""
        controller = ReSETDriftController(
            base_temperature=0.8,
            target_step_entropy=0.5,
            entropy_std=0.2,
            damping_gamma=0.5
        )

        # High entropy distribution (flatter)
        high_ent_probs = torch.full((10,), 0.1)

        # Feed tokens and then trigger boundary
        for _ in range(5):
            controller.step(high_ent_probs, token_str="word")

        # Boundary trigger
        new_temp = controller.step(high_ent_probs, token_str="\n")

        # Because entropy was higher than target, temperature should cool down
        self.assertLess(new_temp, 0.8)

    def test_reset_drift_temperature_warming(self):
        """Verify that overly confident collapse causes temperature warming."""
        controller = ReSETDriftController(
            base_temperature=0.8,
            target_step_entropy=2.0,
            entropy_std=0.2,
            damping_gamma=0.5
        )

        # Low entropy distribution (peaked)
        low_ent_probs = torch.tensor([0.99, 0.01])

        for _ in range(5):
            controller.step(low_ent_probs, token_str="word")

        new_temp = controller.step(low_ent_probs, token_str="\n")
        self.assertGreater(new_temp, 0.8)


if __name__ == "__main__":
    unittest.main()

