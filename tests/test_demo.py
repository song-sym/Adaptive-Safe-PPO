import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path

from run_demo import ROOT, load_inputs
from generate_demo_data import generate
from dc_demo.optimizer import SingleSolve
from dc_demo.validation import validate_result
from dc_demo.workload import Job


class DemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg,cls.profiles,cls.jobs,cls.hour=load_inputs(
            ROOT/'configs/demo.json',ROOT/'data/synthetic_profiles.csv',ROOT/'data/synthetic_jobs.csv')
        cls.problem=SingleSolve(cls.cfg,cls.profiles,cls.jobs,cls.hour,0.70,22.0)
        cls.result=cls.problem.solve()

    def test_default_full_replay(self):
        report=validate_result(self.problem,self.result)
        self.assertTrue(report['passed'])
        self.assertEqual(report['scheduled_jobs'],4)
        self.assertEqual(report['missed_jobs'],0)
        self.assertAlmostEqual(report['terminal_soc'],0.70,places=8)

    def test_independent_replay_rejects_bad_power(self):
        bad=copy.deepcopy(self.result)
        bad['hours'][0]['grid']+=0.1
        with self.assertRaisesRegex(RuntimeError,'power_balance'):
            validate_result(self.problem,bad)

    def test_synthetic_data_reproducible(self):
        with tempfile.TemporaryDirectory() as td:
            generate(td)
            for name in ['synthetic_profiles.csv','synthetic_jobs.csv','metadata.json']:
                self.assertEqual((Path(td)/name).read_bytes(),(ROOT/'data'/name).read_bytes())

    def test_infeasible_external_reserve_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'bad.csv'
            with (ROOT/'data/synthetic_profiles.csv').open(newline='',encoding='utf-8') as f:
                rows=list(csv.DictReader(f))
            rows[22]['reserve_energy_kwh']='100'
            with path.open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            with self.assertRaisesRegex(ValueError,'Infeasible external reserve'):
                load_inputs(ROOT/'configs/demo.json',path,ROOT/'data/synthetic_jobs.csv')

    def test_future_jobs_hidden(self):
        self.assertTrue(all(j.Arrival_Time==self.hour for j in self.jobs))
        self.assertEqual(len(self.jobs),4)

    def test_free_terminal_soc(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['ups']['terminal_mode']='free'
        p=SingleSolve(cfg,self.profiles,[],23,0.70,22.0)
        report=validate_result(p,p.solve())
        self.assertLess(report['terminal_soc'],0.70)

    def test_external_reserve_controls_floor(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['ups']['terminal_mode']='free'
        profiles=copy.deepcopy(self.profiles)
        u=cfg['ups']
        profiles[23]['reserve_energy_kwh']=(0.69-u['soc_min']-u['reserve_soc_buffer'])*u['discharge_efficiency']*u['e_max_kwh']
        p=SingleSolve(cfg,profiles,[],23,0.70,22.0)
        report=validate_result(p,p.solve())
        self.assertAlmostEqual(report['terminal_soc'],0.69,places=6)

    def test_capacity_contention_and_miss_penalty(self):
        cfg=copy.deepcopy(self.cfg)
        cfg['simulation']['server_count']=2
        jobs=[Job(f'overload_{i}',23,1,24,100.,100.) for i in range(3)]
        p=SingleSolve(cfg,self.profiles,jobs,23,0.70,22.0)
        report=validate_result(p,p.solve())
        self.assertEqual(report['scheduled_jobs'],2)
        self.assertEqual(report['missed_jobs'],1)
        self.assertAlmostEqual(report['discounted_miss_penalty'],cfg['objective']['deadline_miss_penalty'])


if __name__=='__main__':
    unittest.main()
