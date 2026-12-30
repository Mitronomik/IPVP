"""D0B: separate paired diagnostic; no edits to original D0."""
import json
from pathlib import Path
import numpy as np
from d0 import RNN, world, split, concat, compare_expand, forecast_macs


def run(seed, mode, condition):
    rng=np.random.default_rng(seed+4000)
    model=RNN.new(3,np.random.default_rng(seed+3000))
    exam0=world(np.random.default_rng(seed+8000),96,0)
    exam1=world(np.random.default_rng(seed+9000),96,1)
    probe=world(np.random.default_rng(seed+10000),64,0)[0]
    obs=np.random.default_rng(seed+2000)
    data=[world(obs,32,int(condition=="switch" and 24<=i<36)) for i in range(48)]
    archive_train=[];archive_val=[]
    costs=0; streak=0; trace=[]; initial=model.serial()
    baseline=None
    for i,block in enumerate(data):
        train,val=split(block,0,24),split(block,24,None)
        past=concat(*archive_train) if archive_train else train
        oldval=concat(*archive_val) if archive_val else val
        replay=split(past,0,24)
        batch=concat(train,replay) if archive_train else train
        for _ in range(12): costs+=model.train(batch)
        before=model.loss(val);costs+=forecast_macs(model,val)
        if i==24: baseline=max(.015,2.*float(np.median([t["local_loss"] for t in trace[16:24]])))
        e=None
        if i>=24:
            streak=streak+1 if before>baseline else 0
            if streak>=3:
                if mode=="adaptive" and model.n+3<=12:
                    model,e,c=compare_expand(seed,model,rng,replay,train,val,oldval,probe,12)
                    costs+=c
                else:
                    for _ in range(12): costs+=model.train(concat(train,replay))
                streak=0
        m=[model.loss(exam0),model.loss(exam1)]
        costs+=forecast_macs(model,exam0)+forecast_macs(model,exam1)
        trace.append({"block":i,"units":model.n,"params":model.params,"local_loss":before,
                      "simple_exam_mse":m[0],"complex_exam_mse":m[1],"mac_estimate":costs,
                      "growth":e})
        if len(archive_train)<4:
            archive_train.append(train);archive_val.append(val)
    return {"seed":seed,"mode":mode,"condition":condition,"initial":initial,
            "final":model.serial(),"trace":trace,"baseline_threshold":baseline,
            "data_seed":seed+2000,"exam_seeds":[seed+8000,seed+9000],
            "mac_estimate":costs}


def main():
    out=Path("diagnostic_results");out.mkdir(exist_ok=True)
    records={}
    for seed in range(20,25):
        for condition in ("stable","switch"):
            for mode in ("fixed3","adaptive"):
                r=run(seed,mode,condition)
                records[seed,condition,mode]=r
                (out/f"{condition}_{mode}_{seed}.json").write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+"\n")
        a=records[seed,"stable","adaptive"]; b=records[seed,"switch","adaptive"]
        c=records[seed,"stable","fixed3"]; d=records[seed,"switch","fixed3"]
        assert a["trace"][:24]==b["trace"][:24]==c["trace"][:24]==d["trace"][:24]
    summary=[]
    for condition in ("stable","switch"):
        for mode in ("fixed3","adaptive"):
            rr=[records[s,condition,mode] for s in range(20,25)]
            summary.append({"condition":condition,"mode":mode,
              "accepted_blocks":[[t["block"] for t in r["trace"] if t["growth"] and t["growth"]["accepted"]] for r in rr],
              "rejected_blocks":[[t["block"] for t in r["trace"] if t["growth"] and not t["growth"]["accepted"]] for r in rr],
              "units_final":[r["trace"][-1]["units"] for r in rr],
              "complex_block35_mse_mean":float(np.mean([r["trace"][35]["complex_exam_mse"] for r in rr])),
              "simple_block23_mse_mean":float(np.mean([r["trace"][23]["simple_exam_mse"] for r in rr])),
              "simple_block35_mse_mean":float(np.mean([r["trace"][35]["simple_exam_mse"] for r in rr])),
              "simple_final_mse_mean":float(np.mean([r["trace"][-1]["simple_exam_mse"] for r in rr])),
              "mac_mean":float(np.mean([r["mac_estimate"] for r in rr]))})
    (out/"summary.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n")
    print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
