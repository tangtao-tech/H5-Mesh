"""H5-Mesh research CLI. Only CPU reference experiments are executable."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from h5mesh.compiler import compile_calls
from h5mesh.scheduler import validate_reference_budget

def plan(path):
    blob = Path(path).read_bytes()
    c = json.loads(blob)
    if not isinstance(c, dict) or type(c.get("schema_version")) is not int or c["schema_version"] != 1:
        raise ValueError("expected schema_version 1")
    if c.get("kind") not in ("planned", "cpu_reference"):
        raise ValueError("invalid experiment kind")
    if not isinstance(c.get("id"), str) or not c["id"]:
        raise ValueError("missing experiment id")
    models, repeats = c.get("models"), c.get("repeats")
    if not isinstance(models,list) or not isinstance(repeats,list) or not models or not repeats:
        raise ValueError("models and repeats must be nonempty arrays")
    if any(not isinstance(m,str) for m in models):
        raise ValueError("models must contain strings")
    calls = [{"model": m, "repeats": r, "calls": compile_calls(m,r)}
             for m in models for r in repeats]
    if c["kind"] == "cpu_reference":
        if c["id"] != "EXP-000" or models != ["M03","M07-local-only"] or repeats != [1,2,4]:
            raise ValueError("reference runner supports the fixed EXP-000 protocol only")
        validate_reference_budget(c.get("device"),c.get("max_seconds"),c.get("paid_budget"))
    return {"config":c,"config_sha256":sha256(blob).hexdigest(),"call_plan":calls}

def main(argv=None):
    p=argparse.ArgumentParser()
    commands=p.add_subparsers(dest="command", required=True)
    commands.add_parser("plan").add_argument("config")
    run=commands.add_parser("run")
    run.add_argument("config")
    run.add_argument("--output", type=Path)
    a=p.parse_args(argv)
    try:
        info=plan(a.config)
        if a.command == "plan":
            print(json.dumps(info,indent=2))
            return 0
        c=info["config"]
        if c["kind"] != "cpu_reference":
            print("Plan only: training and GPU jobs are disabled.",file=sys.stderr)
            return 4
        if a.output and a.output.exists():
            raise ValueError("output already exists; choose a new filename")
    except (ValueError,OSError) as e:
        print(str(e),file=sys.stderr)
        return 2
    try:
        p=subprocess.run([sys.executable,"-m","h5mesh.research.preflight"],
            capture_output=True,text=True,check=True,timeout=c["max_seconds"])
        info.update({"status":"passed", "scope":"cpu_reference_only", "result":json.loads(p.stdout)})
        encoded=json.dumps(info,indent=2)+"\n"
        if a.output:
            a.output.parent.mkdir(parents=True,exist_ok=True)
            with a.output.open("x",encoding="utf-8") as stream: stream.write(encoded)
            print(a.output)
        else:
            print(encoded,end="")
        return 0
    except (ValueError,OSError,subprocess.SubprocessError) as e:
        print(getattr(e,"stderr",None) or str(e),file=sys.stderr)
        return 5
