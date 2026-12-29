"""Small bounded recurrent world model; real allocated tensor growth, NumPy only."""
from dataclasses import dataclass
import argparse, copy, json
from pathlib import Path
import numpy as np


@dataclass
class RNN:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    b: np.ndarray
    c: np.ndarray

    @classmethod
    def new(cls, n, rng):
        return cls(rng.normal(0, .35, (n, 4)), rng.normal(0, .2 / np.sqrt(n), (n, n)),
                   rng.normal(0, .3, (2, n)), np.zeros(n), np.zeros(2))

    @property
    def n(self): return len(self.b)

    @property
    def params(self): return sum(x.size for x in self.arrays())

    def arrays(self): return [self.A, self.B, self.C, self.b, self.c]

    def forward(self, X, h0=None):
        h = np.zeros((len(X), self.n)) if h0 is None else h0.copy()
        H = [h]
        for x in X.transpose(1, 0, 2):
            h = np.tanh(x @ self.A.T + h @ self.B.T + self.b)
            H.append(h)
        H = np.stack(H, axis=1)
        return H[:, 1:] @ self.C.T + self.c, H

    def loss(self, data):
        X, Y = data
        P, _ = self.forward(X)
        return float(np.mean((P-Y)**2))

    def grad(self, data):
        X, Y = data
        P, H = self.forward(X)
        dP = 2 * (P-Y) / P.size
        dA, dB, dC, db, dc = [np.zeros_like(x) for x in self.arrays()]
        dC[:] = dP.reshape(-1, 2).T @ H[:, 1:].reshape(-1, self.n)
        dc[:] = dP.sum(axis=(0, 1))
        dh = np.zeros((len(X), self.n))
        for t in reversed(range(X.shape[1])):
            dz = (dP[:, t] @ self.C + dh) * (1-H[:, t+1]**2)
            dA += dz.T @ X[:, t]
            dB += dz.T @ H[:, t]
            db += dz.sum(axis=0)
            dh = dz @ self.B
        return [dA, dB, dC, db, dc]

    def train(self, data, lr=.06):
        G = self.grad(data)
        norm = np.sqrt(sum(np.sum(g*g) for g in G))
        s = min(1., 1./max(float(norm), 1e-12))
        for a,g in zip(self.arrays(), G):
            a -= lr*s*g
        # MAC estimate for affine maps in forward and gradient, excludes nonlinearities.
        return int(data[0].shape[0]*data[0].shape[1]*3*(4*self.n+self.n**2+2*self.n))

    def grow(self, k, rng, cap=None):
        if k <= 0 or (cap is not None and self.n+k > cap):
            raise ValueError("invalid or over-budget growth")
        n = self.n
        m = RNN.new(n+k, rng)
        m.A[:n] = self.A
        m.B[:n,:n] = self.B
        m.B[:n,n:] = 0
        m.C[:,:n] = self.C
        m.C[:,n:] = 0
        m.b[:n] = self.b
        m.c[:] = self.c
        return m

    def serial(self):
        return {k:x.tolist() for k,x in zip(("A","B","C","b","c"), self.arrays())}

    @classmethod
    def from_serial(cls, obj):
        return cls(*(np.array(obj[k], dtype=np.float64) for k in ("A","B","C","b","c")))


def world(rng, n, law, steps=10):
    p = rng.uniform(-.85,.85,(n,2))
    v = rng.uniform(-.6,.6,(n,2))
    U = rng.uniform(-1,1,(n,steps,2))
    xs,ys = [],[]
    for t in range(steps):
        u=U[:,t]
        xs.append(np.concatenate([p,u],axis=1))
        if law == 0:
            v = .58*v + .55*u
            p = np.tanh(.55*p + .71*v)
        else:
            v = .45*v + .75*u + .24*p[:,::-1]
            p = np.tanh(1.05*p + .60*v + 1.1*(p[:,::-1]*u) +
                        .35*np.sin(4*p[:,::-1]+2*u))
        ys.append(p.copy())
    return np.stack(xs,axis=1),np.stack(ys,axis=1)


def concat(*items):
    return tuple(np.concatenate([p[i] for p in items]) for i in range(2))


def split(data, start, end=None):
    return tuple(x[start:end] for x in data)


def forecast_macs(model, data):
    return int(data[0].shape[0]*data[0].shape[1]*(model.n**2+6*model.n))


def compare_expand(seed, model, rng, archive, train, val, oldval, probes, cap):
    # All checks use observed data; exam trajectories are not passed.
    base = copy.deepcopy(model)
    expanded = model.grow(3,rng,cap)
    before,h = model.forward(probes)
    after,H = expanded.forward(probes)
    state = h[:,-1]
    nxt = probes[:,:1]
    p0,_=model.forward(nxt,state)
    p1,_=expanded.forward(nxt,np.pad(state,((0,0),(0,3))))
    discrepancy=float(max(np.max(abs(before-after)),np.max(abs(p0-p1))))
    assert discrepancy < 1e-12
    cost = forecast_macs(model,(probes,None))+forecast_macs(expanded,(probes,None))
    d=concat(train,archive)
    for _ in range(12):
        cost += base.train(d)+expanded.train(d)
    current=[base.loss(val),expanded.loss(val)]
    previous=[base.loss(oldval),expanded.loss(oldval)]
    cost += sum(forecast_macs(m,d) for m in (base,expanded) for d in (val,oldval))
    accepted=bool(current[1] <= .98*current[0] and previous[1] <= 1.05*previous[0])
    result = expanded if accepted else base
    e={"before_n":model.n,"candidate_n":expanded.n,"after_n":result.n,
       "before_params":model.params,"candidate_params":expanded.params,
       "after_params":result.params,"invariance_max":discrepancy,
       "validation_no_grow":current[0],"validation_grow":current[1],
       "archive_no_grow":previous[0],"archive_grow":previous[1],
       "accepted":accepted,"selection_compute":cost}
    return result,e,cost


def run(seed, mode):
    rng = np.random.default_rng(seed+4000)
    init = np.random.default_rng(seed+3000)
    model = RNN.new(12 if mode=="fixed12" else 3, init)
    exam0=world(np.random.default_rng(seed+8000),96,0)
    exam1=world(np.random.default_rng(seed+9000),96,1)
    probe=world(np.random.default_rng(seed+10000),64,0)[0]
    # Separate seed streams: expansion never changes shared observations.
    obs_rng=np.random.default_rng(seed+2000)
    data=[world(obs_rng,32,0 if i<12 or i>=24 else 1) for i in range(36)]
    # Archive past training/validation, never exam; keep bounded past first four.
    archive_train=[];archive_val=[]
    costs=0; streak=0; trace=[]; initial=model.serial()
    for i, block in enumerate(data):
        train,val=split(block,0,24),split(block,24,None)
        past=concat(*archive_train) if archive_train else train
        oldval=concat(*archive_val) if archive_val else val
        # Deterministic limited replay from earlier observed train blocks.
        replay=split(past,0,24)
        batch=concat(train,replay) if archive_train else train
        for _ in range(4): costs+=model.train(batch)
        before=model.loss(val); costs+=forecast_macs(model,val)
        streak = streak+1 if before>.02 else 0
        e=None
        if streak>=2:
            if mode=="grow3" and model.n+3<=12:
                model,e,c=compare_expand(seed,model,rng,replay,train,val,oldval,probe,12)
                costs+=c
            else:
                # Match training opportunity at own trigger, not total MAC count.
                for _ in range(12): costs+=model.train(concat(train,replay))
            streak=0
        # all exam values logged only, never used in model selection
        metrics=[model.loss(exam0),model.loss(exam1)]
        costs+=forecast_macs(model,exam0)+forecast_macs(model,exam1)
        trace.append({"block":i,"units":model.n,"params":model.params,"local_loss":before,
                      "simple_exam_mse":metrics[0],"complex_exam_mse":metrics[1],"mac_estimate":costs,
                      "growth":e})
        if len(archive_train)<4:
            archive_train.append(train);archive_val.append(val)
    return {"seed":seed,"mode":mode,"initial":initial,"final":model.serial(),
            "trace":trace,"data_seed":seed+2000,"exam_seeds":[seed+8000,seed+9000],
            "estimated_total_macs":costs,
            "note":"shared pre-generated action trajectories; not autonomous exploration"}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",default="results")
    parser.add_argument("--seeds",type=int,default=5)
    args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    records=[]
    for seed in range(args.seeds):
        for mode in ("fixed3","fixed12","grow3"):
            r=run(seed,mode)
            (out/f"{mode}_{seed}.json").write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n")
            records.append(r)
    summaries=[]
    for mode in ("fixed3","fixed12","grow3"):
        rr=[r for r in records if r["mode"]==mode]
        summaries.append({"mode":mode,"n":len(rr),
          "units_final":[r["trace"][-1]["units"] for r in rr],
          "params_final":[r["trace"][-1]["params"] for r in rr],
          "grow_events":[sum(e["growth"] is not None and e["growth"]["accepted"] for e in r["trace"]) for r in rr],
          "simple_final_mean":float(np.mean([r["trace"][-1]["simple_exam_mse"] for r in rr])),
          "complex_after_phase2_mean":float(np.mean([r["trace"][23]["complex_exam_mse"] for r in rr])),
          "complex_final_mean":float(np.mean([r["trace"][-1]["complex_exam_mse"] for r in rr])),
          "simple_after_phase1_mean":float(np.mean([r["trace"][11]["simple_exam_mse"] for r in rr])),
          "mac_estimate_mean":float(np.mean([r["estimated_total_macs"] for r in rr]))})
    (out/"summary.json").write_text(json.dumps(summaries,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summaries,indent=2))
if __name__=="__main__": main()
