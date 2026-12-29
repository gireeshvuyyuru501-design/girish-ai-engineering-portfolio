import json
import threading
import urllib.request
import unittest
from pathlib import Path
import numpy as np
from lab.features import encode, neighbors
from lab.train import pack, pairs
from lab.serve import API,HTTPServer,ort


class Lab(unittest.TestCase):
    def test_neighbors(self):
        x = encode(["west truck", "west truck", "blue water"])
        self.assertTrue(any(i==0 and j==1 and v>.99 for i,j,v in neighbors(x)))

    def test_mask(self):
        _,y = pack([{"instruction":"test","output":"ok"}],"cpu")
        self.assertEqual(y[0,:8].tolist(),[-100]*5+[111,107,258])

    def test_preferences(self):
        with self.assertRaises(ValueError):
            pairs([{"instruction":"test","output":"unchanged"}],None)

    def test_split(self):
        def keys(f):
            return {json.loads(s)["instruction"] for s in Path("run/"+f+".jsonl").read_text().splitlines()}
        self.assertFalse(keys("sft") & keys("heldout"))
        self.assertEqual(len(keys("sft")),48)

    def test_selection(self):
        m = json.loads(Path("run/metrics.json").read_text())
        self.assertEqual(m[m["serving_stage"]+"_heldout_answer_nll"],
                         min(m["pretrain_heldout_answer_nll"],m["sft_heldout_answer_nll"],m["dpo_heldout_answer_nll"]))

    def test_http(self):
        with HTTPServer(("127.0.0.1",0),API) as srv:
            srv.model = ort.InferenceSession("run/repository/curator/1/model.onnx",providers=["CPUExecutionProvider"])
            threading.Thread(target=srv.serve_forever,daemon=True).start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}/generate"
                data = Path("run/heldout.jsonl").read_text().splitlines()[0].encode()
                with urllib.request.urlopen(url,data,timeout=10) as res:
                    result = json.load(res)
                self.assertTrue(result["completion"])
                print(result)
                with self.assertRaises(urllib.error.HTTPError):
                    urllib.request.urlopen(url,b'{}',timeout=5)
            finally:
                srv.shutdown()

class Guard(unittest.TestCase):
    def test_unknown(self):
        from lab.guard import validate
        self.assertIsNone(validate("unrelated","response")["answer"])

    def test_correction(self):
        from lab.guard import validate
        prompt = "Summarize solar farms with 29 records and 2 exceptions."
        a = validate(prompt,"wrong")
        self.assertEqual(a,dict(answer="solar farms: 27 normal, 2 exceptions.",source="arithmetic"))
        self.assertEqual(validate(prompt,a["answer"])["source"],"model")

class Live(unittest.TestCase):
    def test_readonly(self):
        import tempfile
        from curator import Curator
        from replay import examples
        from lab.live import snapshot
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"sample.db"
            c = Curator(path)
            c.ingest(list(examples())[:15])
            self.assertEqual(len(snapshot(path)),12)
            c.db.close()

class Baseline(unittest.TestCase):
    def test_abstention(self):
        from lab.tabular import predict
        model = json.loads(Path("run/count_model.json").read_text())
        self.assertIsNone(predict("Summarize solar farms with 100 records and 2 exceptions.",model))
        self.assertEqual(predict("Summarize solar farms with 29 records and 2 exceptions.",model),
                         "solar farms: 27 normal, 2 exceptions.")
