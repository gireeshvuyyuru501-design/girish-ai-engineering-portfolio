import os
import tempfile
import unittest
from curator import Curator
from replay import examples

class Tests(unittest.TestCase):
    def setUp(self):
        self.c = Curator()
        self.rows = list(examples())

    def test_update(self):
        a,b = self.rows[:2]
        self.c.ingest([b])
        s = self.c.ingest([a])
        self.assertEqual((s["duplicates"],s["selected"][0]["quality"]),(1,a["quality"]))

    def test_atomic(self):
        for invalid in [None, {}, dict(self.rows[0],quality=float("nan")),dict(self.rows[0],output=" ")]:
            with self.assertRaises(ValueError):
                self.c.ingest([self.rows[0],invalid])
        self.assertEqual(self.c.snapshot()["unique"],0)

    def test_replay(self):
        s = self.c.ingest(self.rows)
        self.assertEqual((s["unique"],s["duplicates"]),(240,60))
        self.assertEqual(self.c.ingest(self.rows)["selected"],s["selected"])

    def test_coverage(self):
        s = self.c.ingest(self.rows)
        self.assertEqual(len(s["selected"]),12)
        self.assertEqual(len({r["cluster"] for r in s["selected"]}),6)

    def test_restart(self):
        with tempfile.TemporaryDirectory() as d:
            a = Curator(d+"/data")
            a.ingest(self.rows[:2])
            a.db.close()
            self.assertEqual(Curator(d+"/data").snapshot()["unique"],1)

    def test_limits(self):
        for b in [[],self.rows*2]:
            with self.assertRaises(ValueError):
                self.c.ingest(b)

    @unittest.skipUnless(os.getenv("TEST_GPU")=="1","requires RAPIDS and CUDA")
    def test_gpu(self):
        s = Curator(gpu=True).ingest(self.rows)
        self.assertEqual((s["unique"],len(s["selected"])),(240,12))
        self.assertGreater(s["mean_norm"],0)
