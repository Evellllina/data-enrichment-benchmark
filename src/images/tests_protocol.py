import unittest
import tempfile
from pathlib import Path

from protocol import plan, select, batches, dump, read


def fixture():
    rows=[]
    for i in range(125):
        split="train" if i<100 else "val" if i<112 else "test"
        rows.append(dict(uid=f"base:{i}",source="base",image_id=str(i),split=split,sha256=f"b{i}"))
    rows.extend(dict(uid=f"manual:{i}",source="manual",image_id=str(i),split="extra",sha256=f"m{i}") for i in range(50))
    rows.extend(dict(uid=f"crop:{i}",source="crop",image_id=str(i),sources=[str(i%100)],split="extra",sha256=f"c{i}") for i in range(200))
    rows.extend(dict(uid=f"paste:{i}",source="paste",image_id=str(i),sources=[str(i%100),str((i+1)%100)],split="extra",sha256=f"p{i}") for i in range(100))
    rows.append(dict(uid="paste:999",source="paste",image_id="999",sources=["10","115"],split="extra",sha256="bad"))
    return rows


class ProtocolTests(unittest.TestCase):
    def test_folds(self):
        rows=fixture()
        p=plan(rows)
        self.assertEqual(len(p["invalid_synthetic"]),1)
        self.assertEqual(p,plan(list(reversed(rows))))
        vals=[]
        for f in range(1,6):
            b,_=select(rows,p,f,1)
            vals.extend(x["uid"] for x in b["val"])
            ids={x["image_id"] for x in b["train"]}
            all_syn={}
            for e in range(1,7):
                data,spec=select(rows,p,f,e)
                self.assertEqual(spec["val"],[r["uid"] for r in b["val"]])
                self.assertFalse(set(spec["train"])&set(spec["val"]))
                self.assertFalse(set(spec["train"])&set(spec["test"]))
                syn=[r for r in data["train"] if "sources" in r]
                self.assertTrue(all(set(r["sources"])<=ids for r in syn))
                all_syn[e]={r["uid"] for r in syn}
            self.assertEqual(len(all_syn[3]),50)
            self.assertEqual(all_syn[3],all_syn[4])
            self.assertTrue(all_syn[3]<=all_syn[5])
            self.assertEqual(all_syn[5],all_syn[6])
        self.assertEqual(len(vals),100)
        self.assertEqual(len(set(vals)),100)

    def test_baseline_stable(self):
        rows=fixture()
        p=plan(rows)
        base=[r for r in rows if r["source"]=="base"]
        only=plan(base)
        for f in range(1,6):
            self.assertEqual(p["folds"][str(f)]["experiments"]["1"],only["folds"][str(f)]["experiments"]["1"])

    def test_duplicates(self):
        rows=fixture()
        rows[0]["sha256"]=rows[115]["sha256"]
        rows[2]["sha256"]=rows[1]["sha256"]
        p=plan(rows)
        self.assertIn("base:0",p["duplicate_holdout_exclusions"])
        for f in range(1,6):
            d,s=select(rows,p,f,1)
            val=set(s["val"])
            self.assertEqual("base:1" in val,"base:2" in val)

    def test_sampler(self):
        a=list(batches(19,8,42,0,100))
        self.assertEqual(a[43:],list(batches(19,8,42,43,100)))
        self.assertTrue(all(len(x)==8 for x in a))
        flat=[i for b in a for i in b]
        for start in range(0,len(flat)-18,19):
            self.assertEqual(set(flat[start:start+19]),set(range(19)))

    def test_missing_provenance(self):
        rows=fixture()
        del rows[-1]["sources"]
        with self.assertRaises(ValueError):
            plan(rows)

    def test_file_atomic(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"out.json"
            dump(f,{"a":1})
            dump(f,{"a":2})
            self.assertEqual(read(f),{"a":2})


if __name__=="__main__":
    unittest.main()
