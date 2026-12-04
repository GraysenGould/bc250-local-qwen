import unittest
from summarize_bc250 import summarize

def row(policy,task,passed,tokens=100,seconds=10):
    return dict(policy=policy,task_id=task,scoring={'passed':passed},tokens=tokens,
                timings={'predicted_n':tokens,'predicted_ms':seconds*1000},
                wall_seconds=seconds+1,reached_limit=False,sha256=str(task))

class Reporting(unittest.TestCase):
    def test_relative_not_percentage_point_gate(self):
        rows=[row('ar',i,i<10) for i in range(20)]
        rows += [row('gap1',i,i<8) for i in range(20)]
        s=summarize(rows)[1]
        self.assertEqual(s['relative_score_loss'],.2)
        self.assertFalse(s['quality_gate'])
        rows += [row('gap05',i,i<9) for i in range(20)]
        self.assertTrue(summarize(rows)[2]['quality_gate'])
    def test_aggregate_rate_not_mean_of_rates(self):
        rows=[row('ar',0,True,100,1),row('ar',1,True,100,9)]
        self.assertEqual(summarize(rows)[0]['decode_tps'],19.8)
    def test_incomplete_tasks_excluded_from_pair(self):
        rows=[row('ar',0,True),row('ar',1,False),row('gap1',0,True)]
        s=summarize(rows)[1]
        self.assertEqual(s['pairs'],1)
        self.assertEqual(s['baseline_passes'],1)

if __name__=='__main__':unittest.main()
