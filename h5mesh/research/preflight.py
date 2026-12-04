"""Independent NumPy reference preflight; no production checkout or training."""
import hashlib
import json
import random
import time
import numpy as np
from h5mesh.compiler import compile_calls

TOL = 1e-12

def ln(x):
    c = x - x.mean(axis=-1, keepdims=True)
    inv = (np.mean(c*c, axis=-1, keepdims=True) + 1e-5)**-0.5
    return c*inv, inv

def dln(g, z, inv):
    return inv * (g - g.mean(-1, keepdims=True) - z*(g*z).mean(-1, keepdims=True))

def block(x, w):
    z, ix = ln(x)
    q, k, v = [z@w[n] for n in ('q','k','v')]
    scale = q.shape[-1]**-0.5
    s = (q@k.T)*scale
    s[np.triu_indices(len(x), 1)] = -np.inf
    p = np.exp(s-s.max(-1,keepdims=True))
    p /= p.sum(-1,keepdims=True)
    t = p@v
    y = x + t@w['o']
    u, iy = ln(y)
    h = np.tanh(u@w['i'])
    return y+h@w['f'], (z,ix,q,k,v,scale,p,t,u,iy,h)

def backward(g, w, c):
    z,ix,q,k,v,scale,p,t,u,iy,h = c
    d = {'f':h.T@g}
    dh = (g@w['f'].T)*(1-h*h)
    d['i'] = u.T@dh
    gy = g + dln(dh@w['i'].T,u,iy)
    d['o'] = t.T@gy
    gt = gy@w['o'].T
    dp = gt@v.T
    ds = p*(dp-(dp*p).sum(-1,keepdims=True))
    gq, gk, gv = (ds@k)*scale,(ds.T@q)*scale,p.T@gt
    for n,gz in zip(('q','k','v'),(gq,gk,gv)):
        d[n] = z.T@gz
    gx = gy + dln(gq@w['q'].T + gk@w['k'].T + gv@w['v'].T,z,ix)
    return gx,d

def run(x, weights, pattern, probe):
    trace = []
    for name in pattern:
        x,c = block(x,weights[name])
        trace.append((name,c))
    g=x+probe
    grad={n:{k:np.zeros_like(v) for k,v in w.items()} for n,w in weights.items()}
    for n,c in reversed(trace):
        g,d = backward(g,weights[n],c)
        for k,v in d.items():
            grad[n][k]+=v
    return x, g, grad, ''.join(n for n,c in trace)

def architecture():
    rng = np.random.default_rng(20261204)
    x,probe = rng.normal(size=(5,8)),rng.normal(size=(5,8))
    w={n:{k:rng.normal(scale=0.24,size=s) for k,s in
          [('q',(8,8)),('k',(8,8)),('v',(8,8)),('o',(8,8)),('i',(8,16)),('f',(16,8))]} for n in 'AB'}
    local=lambda r: ''.join(compile_calls('M07-local-only', r))
    stack=lambda r: ''.join(compile_calls('M03', r))
    a,b=[run(x,w,f(1),probe) for f in (local,stack)]
    delta=lambda x,y: float(np.max(np.abs(x-y)))
    diffs=[delta(a[0],b[0]),delta(a[1],b[1]),max(delta(a[2][n][k],b[2][n][k]) for n in w for k in w[n])]
    assert a[3]==b[3]=='AB' and max(diffs)<=TOL
    a,b=[run(x,w,f(2),probe) for f in (local,stack)]
    assert a[3]=='AABB' and b[3]=='ABAB' and sorted(a[3])==sorted(b[3])
    a4,b4=[run(x,w,f(4),probe) for f in (local,stack)]
    assert a4[3]=='AAAABBBB' and b4[3]=='ABABABAB'
    error=0.0
    count=0
    for result in (a,b):
        def loss():
            out=x
            for n in result[3]:
                out,_=block(out,w[n])
            return float(np.sum(out*probe + out*out/2))
        checks=[(x,result[1],(int(i),int(j))) for i,j in ((0,0),(2,3),(4,7))]
        checks += [(w[n][k],result[2][n][k],idx) for n in w for k in w[n] for idx in ((0,0),(2,3))]
        for var,grad,idx in checks:
            orig=var[idx]
            var[idx]=orig+1e-5
            hi=loss()
            var[idx]=orig-1e-5
            lo=loss()
            var[idx]=orig
            error=max(error,abs(float(grad[idx])-(hi-lo)/2e-5))
            count+=1
    assert error<1e-7
    return dict(r1_trace='AB', r1_max_abs_diff=dict(output=diffs[0], input_grad=diffs[1], parameter_grad=diffs[2]),
                r1_tolerance=TOL, r2_traces=[a[3],b[3]], r4_traces=[a4[3],b4[3]],r2_max_output_diff=delta(a[0],b[0]),
                finite_difference_checks=count, max_absolute_gradient_error=error)

def interpret(x,p):
    for o,v in p:
        x={'A':lambda: x+v,'S':lambda:x-v,'M':lambda:x*v}[o]()%97
    return x

def affine(x,p):
    a,b=1,0
    for o,v in p:
        c,d={'A':(1,v),'S':(1,-v),'M':(v,0)}[o]
        a,b=c*a%97,(c*b+d)%97
    return (a*x+b)%97

def data():
    seeds={'train':6101,'dev':6102,'id':6103,'ood':6104,'swap':6105}
    counts={'train':2048,'dev':256,'id':256,'ood':256,'swap':256}
    found, sets, details = set(), {}, {}
    assert interpret(7,(('A',5),('M',3),('S',4)))==32
    for split,seed in seeds.items():
        rng=random.Random(seed)
        xs=[]
        while len(xs)<counts[split]:
            length=rng.randint(9,16) if split in ('ood','swap') else rng.randint(2,8)
            p=tuple((rng.choice('ASM'),rng.randrange(97)) for _ in range(length))
            x=rng.randrange(97)
            members=[p]
            if split=='swap':
                if ('M',0) in p:
                    continue
                ix=[i for i in range(length-1) if {p[i][0],p[i+1][0]}=={'A','M'}]
                if not ix:
                    continue
                i=rng.choice(ix)
                pp=p[:i]+(p[i+1],p[i])+p[i+2:]
                if interpret(x,p)==interpret(x,pp):
                    continue
                assert sorted(p)==sorted(pp)
                members.append(pp)
            keys=[(x,m) for m in members]
            if any(k in found for k in keys):
                continue
            found.update(keys)
            for _,m in keys:
                y=interpret(x,m)
                assert y==affine(x,m)
                xs.append((x,m,y))
        sets[split]={(x,p) for x,p,y in xs}
        details[split]=dict(n=len(xs), lengths=[min(len(p) for x,p,y in xs),max(len(p) for x,p,y in xs)],
                            mul_zero=sum(('M',0) in p for x,p,y in xs), label_values=len({y for x,p,y in xs}),
                            data_sha256=hashlib.sha256(json.dumps(xs,separators=(',',':')).encode()).hexdigest())
    assert sum(len(s) for s in sets.values())==len(set.union(*sets.values()))
    return dict(split_seeds=seeds, checked_labels=len(found), swap_pairs=counts['swap']//2,
                exact_input_overlap=0, splits=details)

if __name__=='__main__':
    t=time.perf_counter()
    r=dict(numpy=np.__version__, architecture=architecture(), t01=data())
    r['seconds']=round(time.perf_counter()-t,4)
    print(json.dumps(r,indent=2))
