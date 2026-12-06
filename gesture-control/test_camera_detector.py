"""Test inference routing from known boxes and probabilities without loading weights."""
import io
import unittest

from PIL import Image

from demo_server import Detector


def detection(box, label="hand"):
    return {"box": box, "label": label, "score": .82}


class FixtureDetector(Detector):
    def __init__(self, localizer, rgb, classifications):
        self.Image = Image
        self.model = "rgb"
        self.locator = "localizer"
        self.meta = self.roi_meta = {"score_threshold": .6}
        self.loc_meta = {}
        self.loc_threshold = .2
        self.returns = {"localizer": localizer, "rgb": rgb}
        self.classifications = classifications

    def detect(self, image, model, meta, threshold):
        return [dict(box) for box in self.returns[model]]

    def classify(self, image, proposals):
        assert len(proposals) == len(self.classifications)
        return zip(*self.classifications)


class CameraRoutingTests(unittest.TestCase):
    near = [.1, .15, .45, .65]
    far = [.8, .08, .9, .21]

    @classmethod
    def setUpClass(cls):
        stream = io.BytesIO()
        Image.new("RGB", (40, 30)).save(stream, "JPEG")
        cls.jpeg = stream.getvalue()

    def test_close_localizer_proposal_overrides_rgb_and_keeps_distant_hand(self):
        model = FixtureDetector([detection(self.near)], [detection(self.near, "palm"), detection(self.far, "fist")],
                                [("like", .91)])
        result = model.infer_with_source(self.jpeg)
        self.assertEqual([(b["label"], b["source"]) for b in result["boxes"]], [("like", "roi"), ("fist", "rgb")])
        self.assertEqual(result["roi_hands"][0]["proposal_source"], "locator")

    def test_other_and_low_score_are_silent_even_when_rgb_would_activate(self):
        for classification in (("other", .99), ("like", .52)):
            with self.subTest(classification=classification):
                model = FixtureDetector([], [detection(self.near, "palm")], [classification])
                result = model.infer_with_source(self.jpeg)
                self.assertEqual(result["boxes"], [])
                self.assertEqual(result["locator_count"], 0)
                hand = result["roi_hands"][0]
                self.assertEqual(hand["proposal_source"], "rgb")
                self.assertEqual(hand["roi_label"], classification[0])
                self.assertFalse(hand["accepted"])

    def test_distant_only_and_empty_frames_do_not_invoke_roi(self):
        for rgb in ([], [detection(self.far, "fist")]):
            model = FixtureDetector([detection(self.far)], rgb, [])
            result = model.infer_with_source(self.jpeg)
            self.assertEqual(result["source"], "rgb")
            self.assertEqual(result["roi_hands"], [])
            self.assertEqual(len(result["boxes"]), len(rgb))
            self.assertEqual(result["locator_count"], 1)


if __name__ == "__main__":
    unittest.main()
