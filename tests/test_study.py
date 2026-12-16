import unittest
from study import study as s


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = s.run()

    def test_labels(self):
        train, test, yr, yt = s.split()
        self.assertEqual((len(yr), len(yt), int(yt.sum())), (398, 171, 64))

    def test_holdout(self):
        for r in self.rows:
            self.assertEqual(r['tp'] + r['fn'], 64)
            self.assertEqual(r['tn'] + r['fp'], 107)

    def test_train_only(self):
        self.assertLess(self.rows[1]['training_rows'], self.rows[0]['training_rows'])

    def test_positive_class(self):
        import numpy as np
        row = s.evaluate([0, 1, 1], np.array([.1, .2, .5]), .5)
        self.assertEqual((row['fn'], row['tp'], row['fp']), (1, 1, 0))
