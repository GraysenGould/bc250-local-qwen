import json
from pathlib import Path
import tempfile
import unittest

from summarize_lossy import summarize


def row(task,policy,passed,tokens=100,tps=20,wall=6):
    return dict(task_id=task,policy=policy,scoring={"passed":passed},tokens=tokens,
        decode_tps=tps,wall_seconds=wall,relaxed_tokens=int(policy!="ar"),
        sha256=policy, reached_limit=False,peak_gb=6,dataset_sha256="data",
        target_revision="target",draft_revision="draft",max_tokens=512,block=16,
        temperature=0,thinking=False,versions={"test":"1"})


class ReportingTests(unittest.TestCase):
    def run_rows(self,rows):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"rows.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows))
            return summarize([path])

    def test_relative_loss_and_unpaired_exclusion(self):
        rows=[]
        for i in range(10):
            rows.extend([row(str(i),"ar",True),row(str(i),"gap1",i!=0,tps=40,wall=3)])
        rows.append(row("extra","ar",True))
        _, report=self.run_rows(rows)
        self.assertEqual(report["gap1"]["n"],10)
        self.assertAlmostEqual(report["gap1"]["relative_score_change"],-10)
        self.assertEqual(report["gap1"]["e2e_speedup"],2)
        self.assertEqual(report["gap1"]["e2e_speedup_ci95"],(2,2))
        self.assertEqual(report["gap1"]["regressions"],["0"])

    def test_aggregate_not_arithmetic_tps(self):
        _,report=self.run_rows([row("a","ar",True,tps=10),row("b","ar",True,tps=30)])
        self.assertAlmostEqual(report["ar"]["decode_tps"],15)

    def test_duplicate_rejected(self):
        with self.assertRaises(ValueError):
            self.run_rows([row("a","ar",True),row("a","ar",True)])

    def test_incompatible_settings_rejected(self):
        bad=row("a","gap1",True)
        bad["max_tokens"]=100
        with self.assertRaises(ValueError):
            self.run_rows([row("a","ar",True),bad])


if __name__=="__main__":
    unittest.main()
