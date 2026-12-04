import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from h5mesh.compiler import compile_calls
from h5mesh.datasets.programs import Program, check_disjoint, execute, generate
from h5mesh.evaluator import exact_match, paired_match
from h5mesh.scheduler import validate_reference_budget

class Contracts(unittest.TestCase):
    def test_schedules(self):
        for r in (1,2,4):
            self.assertEqual(compile_calls("M03",r),("A","B")*r)
            self.assertEqual(compile_calls("M07-local-only",r),("A",)*r+("B",)*r)
            self.assertEqual(len(set(compile_calls("M01",r))),2*r)
        for model,r in (("M06",1),("M03",3),("M03",True)):
            with self.assertRaises(ValueError): compile_calls(model,r)

    def test_task_oracles(self):
        self.assertEqual(execute(Program("T01",(7,),(("ADD",5),("MUL",3),("SUB",4)))),(32,))
        self.assertEqual(execute(Program("T01",(7,),(("ADD",5),("MUL",0),("SUB",1)))),(96,))
        self.assertEqual(execute(Program("T07",(1,2),(("X_ADD_Y",0),("Y_MUL",2),("X_ADD_Y",0)))),(7,4))

    def test_splits(self):
        for task in ("T01","T07"):
            a=list(generate(task,101,100,2,8))
            self.assertEqual(a,list(generate(task,101,100,2,8)))
            check_disjoint(a,generate(task,102,100,9,16))
            with self.assertRaises(ValueError): check_disjoint(a,a)
        self.assertEqual(list(generate("T01",1,0,2,8)),[])

    def test_metrics(self):
        self.assertEqual(exact_match([1,0],[1,2]).accuracy,.5)
        self.assertEqual(paired_match([(36,26),(36,36)],[(36,26),(36,26)]).accuracy,.5)
        with self.assertRaises(ValueError): exact_match([1,2],[1])
        with self.assertRaises(ValueError): paired_match([(1,1)],[(1,1)])

    def test_budget(self):
        self.assertIsNone(validate_reference_budget("cpu",30,0))
        for args in (("gpu",30,0),("cpu",0,0),("cpu",30,1),("cpu",30,False)):
            with self.assertRaises(ValueError): validate_reference_budget(*args)

    def test_cli_run_and_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/"run.json"
            p=subprocess.run([sys.executable,"-m","h5mesh","run",
                "configs/experiments/exp000.json","--output",str(out)],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            data=json.loads(out.read_bytes())
            self.assertEqual(data["scope"],"cpu_reference_only")
            self.assertEqual(data["result"]["t01"]["swap_pairs"],128)
            self.assertEqual(data["result"]["architecture"]["r4_traces"],["AAAABBBB","ABABABAB"])
            p=subprocess.run([sys.executable,"-m","h5mesh","run",
                "configs/experiments/exp002.json"],capture_output=True,text=True)
            self.assertEqual(p.returncode,4)

class OptionalTorch(unittest.TestCase):
    def test_paired_output_gradient_and_trace(self):
        try:
            import torch
        except ModuleNotFoundError as exc:
            if exc.name != "torch": raise
            self.skipTest("PyTorch not installed")
        from h5mesh.architectures.torch_models import SequenceModel
        torch.set_num_threads(1)
        torch.manual_seed(17)
        tokens=torch.randint(0,128,(2,7))
        a=SequenceModel("M03",1,128,97)
        b=SequenceModel("M07-local-only",1,128,97)
        b.load_state_dict(a.state_dict())
        x,y=a(tokens),b(tokens)
        self.assertEqual(tuple(x.shape),(2,97))
        torch.testing.assert_close(x,y,atol=0,rtol=0)
        x.square().sum().backward()
        y.square().sum().backward()
        for (an,ap),(bn,bp) in zip(a.named_parameters(),b.named_parameters(),strict=True):
            self.assertEqual(an,bn)
            torch.testing.assert_close(ap.grad,bp.grad,atol=0,rtol=0)
        for model, expected in (("M03","ABAB"),("M07-local-only","AABB")):
            m=SequenceModel(model,2,128,97)
            trace=[]
            for key, block in m.blocks.items():
                block.register_forward_hook(lambda _m,_i,_o,k=key: trace.append(k))
            m(tokens)
            self.assertEqual("".join(trace),expected)
