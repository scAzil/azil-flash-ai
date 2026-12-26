import unittest
from tools.make_profile import choose


class ProfileTests(unittest.TestCase):
    def test_count_distinct_traces(self):
        ranking = choose([list(range(1025)) + [1024] * 200, [512, 7], [512]])
        self.assertEqual(ranking[:3], [512, 7, 0])
        self.assertEqual(len(set(ranking)), 1024)
        self.assertNotIn(1024, ranking)

    def test_order_independent(self):
        a = range(1300)
        b = range(600, 1600)
        self.assertEqual(choose([a, b]), choose([b, a]))

    def test_invalid(self):
        for ids in ([], [-1], [43 * 256], [True]):
            with self.assertRaises(ValueError):
                choose([ids])

class AdmissionTests(unittest.TestCase):
    def test_prior_and_bypass(self):
        from tools.admission import trial
        self.assertEqual(trial([0,1,1,0],1,3,1,{0}),[3,0,1,1])
        self.assertEqual(trial([0,1,1,0],1,0,1,set()),[4,1,1,0])

    def test_threshold(self):
        from tools.admission import trial
        self.assertEqual(trial([1,1,1],1,0,2,set()),[2,0,1,1])
