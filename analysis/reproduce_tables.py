#!/usr/bin/env python3
"""Recompute primary energy summaries, estimator errors, and bootstrap intervals."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
OUT=ROOT/"analysis"
CONFIGS=[("fp32",1),("fp32",8),("fp32",32),("fp16",1),("fp16",8),("fp16",32)]
SEED=20261218
NBOOT=100_000

def primary_summary():
    d=pd.read_csv(DATA/"results_aws_t4_selected_columns.csv")
    d["gross_j_req"]=d["energy_total_J"]/d["n_requests"]
    rows=[]
    for precision,batch in CONFIGS:
        g=d[(d.precision==precision)&(d.batch_size==batch)]
        x=g.gross_j_req.to_numpy(float)
        ci=stats.t.interval(.95,df=len(x)-1,loc=x.mean(),scale=stats.sem(x))
        rows.append({"precision":precision,"batch_size":batch,"n":len(x),
            "gross_J_per_request_mean":x.mean(),"CI95_low":ci[0],"CI95_high":ci[1],
            "J_per_1000_tokens":x.mean()*1000/128,"mean_board_power_W":g.avg_power_W.mean(),
            "mean_throughput_requests_s":g.throughput_req_s.mean(),
            "CV_percent":x.std(ddof=1)/x.mean()*100})
    pd.DataFrame(rows).to_csv(OUT/"table2_primary_summary.csv",index=False)
    return d

def estimator_summary():
    s=pd.read_csv(DATA/"results_aws_t4_codecarbon_selected_columns.csv")
    u=pd.read_csv(DATA/"utilization_per_secondary_run.csv")
    s=s.merge(u[["run_id","utilization_mean_pct"]],on="run_id",validate="one_to_one")
    s["cc_total_W"]=s.codecarbon_energy_kWh*3.6e6/s.codecarbon_duration_s
    s["cc_gpu_W"]=s.codecarbon_gpu_energy_kWh*3.6e6/s.codecarbon_duration_s
    s["tdp_err"]=(70/s.avg_power_W-1)*100
    s["cc_total_err"]=(s.cc_total_W/s.avg_power_W-1)*100
    s["cc_gpu_err"]=(s.cc_gpu_W/s.avg_power_W-1)*100
    s["ccf_measured_err"]=((8+63*s.utilization_mean_pct/100)/s.avg_power_W-1)*100
    s["ccf_50_err"]=((8+63*.5)/s.avg_power_W-1)*100
    rows=[]
    for precision,batch in CONFIGS:
        g=s[(s.precision==precision)&(s.batch_size==batch)]
        rows.append({"precision":precision,"batch_size":batch,"measured_power_W":g.avg_power_W.mean(),
            "mean_utilization_pct":g.utilization_mean_pct.mean(),"70W_error_pct":g.tdp_err.mean(),
            "CodeCarbon_total_error_pct":g.cc_total_err.mean(),"CodeCarbon_GPU_error_pct":g.cc_gpu_err.mean(),
            "CCF_measured_util_error_pct":g.ccf_measured_err.mean(),"CCF_default_50pct_error_pct":g.ccf_50_err.mean()})
    pd.DataFrame(rows).to_csv(OUT/"table3_estimator_summary.csv",index=False)

def bootstrap_comparisons(primary):
    rng=np.random.default_rng(SEED)
    pairs=[(("fp32",1),("fp16",1),"FP16 saving, b1","saving"),
           (("fp32",8),("fp16",8),"FP16 saving, b8","saving"),
           (("fp32",32),("fp16",32),"FP16 saving, b32","saving"),
           (("fp32",1),("fp32",32),"Batching saving, FP32","saving"),
           (("fp16",1),("fp16",32),"Batching saving, FP16","saving"),
           (("fp16",8),("fp16",32),"FP16 b32 increase vs b8","increase")]
    rows=[]
    for a,b,label,mode in pairs:
        x=primary[(primary.precision==a[0])&(primary.batch_size==a[1])].gross_j_req.to_numpy(float)
        y=primary[(primary.precision==b[0])&(primary.batch_size==b[1])].gross_j_req.to_numpy(float)
        mx=x[rng.integers(0,len(x),(NBOOT,len(x)))].mean(axis=1)
        my=y[rng.integers(0,len(y),(NBOOT,len(y)))].mean(axis=1)
        z=(my/mx-1)*100 if mode=="increase" else (1-my/mx)*100
        estimate=(y.mean()/x.mean()-1)*100 if mode=="increase" else (1-y.mean()/x.mean())*100
        rows.append({"comparison":label,"estimate_percent":estimate,"CI95_low_percent":np.quantile(z,.025),
                     "CI95_high_percent":np.quantile(z,.975),"resamples":NBOOT,"seed":SEED})
    pd.DataFrame(rows).to_csv(OUT/"bootstrap_comparisons.csv",index=False)

def main():
    OUT.mkdir(exist_ok=True)
    d=primary_summary()
    estimator_summary()
    bootstrap_comparisons(d)
    print("Recomputed primary summary, estimator comparison, and bootstrap intervals.")

if __name__=="__main__":
    main()
