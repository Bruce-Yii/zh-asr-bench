import unittest
from bench import aggregate, normalize, score


class ScoringTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize("天气，ＡＢＣ １２！"), "天气abc12")

    def test_weighting(self):
        self.assertEqual(aggregate([score("甲", ""), score("乙丙丁", "乙丙丁")])["cer"], 0.25)

    def test_empty_reference(self):
        with self.assertRaises(ValueError):
            score("！", "甲")

    def test_insertion(self):
        self.assertEqual(score("天气", "天气好")["insertions"], 1)
