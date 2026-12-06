"""Camera- and model-free regression cases for the detection-to-command interface."""
import unittest

from demo_server import DemoSession, HandTracker


def hand(label, score, x):
    return {"label": label, "score": score, "box": [x, .35, x + .16, .60]}


class TrackingTests(unittest.TestCase):
    def test_higher_scoring_bystander_cannot_steal_command(self):
        session = DemoSession(0)
        initial = [hand("palm", .94, .10), hand("fist", .62, .71)]
        self.assertEqual(session.observe(initial, 0)["tracking"], {"selected": 0, "state": "initial"})
        for t in (.15, .36, .55):
            boxes = [hand("fist", .99, .72), hand("palm", .62, .13)]
            output = session.observe(boxes, t)
            self.assertEqual(output["tracking"], {"selected": 1, "state": "matched"})
        self.assertEqual(output["controls"]["page"], 1)
        self.assertEqual(output["controls"]["events"], 1)

    def test_mismatch_grace_period_and_fresh_dwell_after_takeover(self):
        session = DemoSession(0)
        left, right = [hand("palm", .90, .10)], [hand("palm", .95, .73)]
        for t in (0, .18, .37):
            session.observe(left, t)
        for t in (.45, .75):
            self.assertEqual(session.observe(right, t)["tracking"], {"selected": None, "state": "holding"})
        output = session.observe(right, .87)
        self.assertEqual(output["tracking"], {"selected": 0, "state": "switched"})
        self.assertIsNone(output["controls"]["action"])
        self.assertIsNone(session.observe(right, 1.08)["controls"]["action"])
        self.assertEqual(session.observe(right, 1.24)["controls"]["action"], "next")

    def test_occlusion_gesture_change_and_stale_stream(self):
        tracker = HandTracker()
        left = hand("palm", .8, .11)
        self.assertEqual(tracker.choose([], 0), (None, "lost"))
        self.assertEqual(tracker.choose([left], .1), (0, "initial"))
        self.assertEqual(tracker.choose([], .2), (None, "holding"))
        self.assertEqual(tracker.choose([hand("like", .75, .13)], .43), (0, "matched"))
        self.assertEqual(tracker.choose([hand("fist", .9, .8)], 2.0), (0, "initial"))
        self.assertEqual(tracker.choose([], 2.1), (None, "holding"))
        self.assertEqual(tracker.choose([], 2.52), (None, "lost"))


if __name__ == "__main__":
    unittest.main()
