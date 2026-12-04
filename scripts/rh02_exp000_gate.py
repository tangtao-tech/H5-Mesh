"""Direct instrumentation of the actual PyTorch blocks; no training."""
import json
import torch
from h5mesh.architectures.torch_models import SequenceModel

def run():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    tokens=torch.randint(0,101,(2,7))
    out={}
    for r in (1,2,4):
        a=SequenceModel("M03",r,101,97)
        b=SequenceModel("M07-local-only",r,101,97)
        b.load_state_dict(a.state_dict())
        traces=[]
        outputs=[]
        for m in (a,b):
            trace=[]
            for key,block in m.blocks.items():
                block.register_forward_hook(lambda _m,_i,_o,k=key: trace.append(k))
            outputs.append(m(tokens))
            traces.append("".join(trace))
        assert traces == ["AB"*r,"A"*r+"B"*r], traces
        rec={"traces":traces, "parameters":sum(p.numel() for p in a.parameters())}
        if r==1:
            x,y=outputs
            x.square().sum().backward()
            y.square().sum().backward()
            gp=list(zip(a.parameters(),b.parameters(),strict=True))
            od=float((x-y).detach().abs().max())
            gd=max(float((p.grad-q.grad).abs().max()) for p,q in gp)
            assert od<=1e-7 and gd<=1e-7
            rec.update(max_abs_output_delta=od,max_abs_parameter_grad_delta=gd,tolerance=1e-7)
        out[r]=rec
    return {"torch":str(torch.__version__),"device":"cpu","seed":17,"repeat":out}

if __name__=="__main__":
    print(json.dumps(run(),indent=2,allow_nan=False))
