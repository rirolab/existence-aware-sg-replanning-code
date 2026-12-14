import unittest
from pathlib import Path


DOMAIN_PATH = (
    Path(__file__).resolve().parents[2]
    / "src/probabilistic_voxel_sg/task_planner/domains/pick_place.pddl"
)


class PickPlaceDomainTest(unittest.TestCase):
    def test_domain_keeps_on_and_in_as_distinct_dynamic_facts(self):
        domain = DOMAIN_PATH.read_text(encoding="utf-8")

        self.assertIn("(on ?object ?target)", domain)
        self.assertIn("(in ?object ?target)", domain)
        self.assertNotIn("located-at", domain)

    def test_domain_has_capability_guarded_pick_and_place_actions(self):
        domain = DOMAIN_PATH.read_text(encoding="utf-8")

        for action in (
            "pick-up", "place-on", "place-in"
        ):
            self.assertIn(f"(:action {action}", domain)
        self.assertNotIn("(:action pick-from", domain)
        self.assertIn("(available ?object)", domain)
        self.assertIn("(forall (?target)", domain)
        self.assertIn("(can-place-on ?target)", domain)
        self.assertIn("(can-place-in ?target)", domain)


if __name__ == "__main__":
    unittest.main()
