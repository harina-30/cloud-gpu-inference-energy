#!/usr/bin/env python3
"""
GPU inference energy benchmark using the NVML cumulative energy counter.

Measures DistilBERT inference energy for several batch sizes and precisions,
with an idle-power baseline, warm-up, randomized run order, and a power-sampling
cross-check. Results are appended to a CSV after every run.

Usage:
    python gpu_energy_bench.py --selftest      # checks the energy counter
    python gpu_energy_bench.py --quick         # smoke test (not for paper results)
    python gpu_energy_bench.py --out results_aws_t4.csv
"""
import argparse
import copy
import csv
import itertools
import json
import math
import os
import platform
import random
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone

import pynvml
import torch


class Gpu:
    def __init__(self, index=0):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)

    def energy_j(self):
        # NVML cumulative energy is reported in millijoules.
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000.0

    def power_w(self):
        return pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def temp_c(self):
        return pynvml.nvmlDeviceGetTemperature(self.h, pynvml.NVML_TEMPERATURE_GPU)

    def sm_clock_mhz(self):
        return pynvml.nvmlDeviceGetClockInfo(self.h, pynvml.NVML_CLOCK_SM)

    def info(self):
        def s(x):
            return x.decode() if isinstance(x, bytes) else x
        d = {
            "gpu_name": s(pynvml.nvmlDeviceGetName(self.h)),
            "driver_version": s(pynvml.nvmlSystemGetDriverVersion()),
        }
        try:
            d["power_limit_w"] = pynvml.nvmlDeviceGetPowerManagementLimit(self.h) / 1000.0
        except pynvml.NVMLError:
            pass
        return d


class PowerSampler:
    """Samples board power and integrates it as a consistency cross-check."""
    def __init__(self, gpu, interval=0.1):
        self.gpu = gpu
        self.interval = interval
        self.samples = []
        self._stop = threading.Event()
        self._thread = None

    def _run(self):
        while not self._stop.is_set():
            self.samples.append((time.perf_counter(), self.gpu.power_w()))
            self._stop.wait(self.interval)

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()
        s = self.samples
        if len(s) < 2:
            return float("nan")
        return sum(0.5 * (s[i][1] + s[i + 1][1]) * (s[i + 1][0] - s[i][0])
                   for i in range(len(s) - 1))


def aws_metadata():
    """Read instance type and region from EC2 IMDSv2; omit availability-zone data."""
    out = {}
    try:
        req = urllib.request.Request(
            "http://169.254.169.254/latest/api/token", method="PUT",
            headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"})
        token = urllib.request.urlopen(req, timeout=1).read().decode()
        for key, path in [
            ("instance_type", "instance-type"),
            ("region", "placement/region"),
        ]:
            r = urllib.request.Request(
                "http://169.254.169.254/latest/meta-data/" + path,
                headers={"X-aws-ec2-metadata-token": token})
            out[key] = urllib.request.urlopen(r, timeout=1).read().decode()
    except Exception:
        pass
    return out


def selftest(gpu):
    print("GPU info:", gpu.info())
    try:
        print("Energy counter reads OK: %.1f J since driver load" % gpu.energy_j())
    except pynvml.NVMLError as err:
        print("FAIL: NVML energy counter unavailable:", err)
        return 1

    def compare(label, work):
        sampler = PowerSampler(gpu)
        sampler.start()
        torch.cuda.synchronize()
        e0, t0 = gpu.energy_j(), time.perf_counter()
        work()
        torch.cuda.synchronize()
        e1, t1 = gpu.energy_j(), time.perf_counter()
        sampled = sampler.stop()
        counter = e1 - e0
        dt = t1 - t0
        diff = 100.0 * (sampled - counter) / counter if counter else float("nan")
        print("%s: counter=%.1f J, sampled=%.1f J (diff %+.1f%%), avg power=%.1f W over %.1f s"
              % (label, counter, sampled, diff, counter / dt, dt))

    compare("idle 10 s", lambda: time.sleep(10))
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)

    def load():
        end = time.perf_counter() + 10
        while time.perf_counter() < end:
            for _ in range(20):
                a @ a
            torch.cuda.synchronize()

    compare("load 10 s", load)
    print("Selftest done. Compare idle/load power and counter vs sampled energy.")
    return 0


def load_models(model_name, device):
    from transformers import AutoModelForSequenceClassification
    m32 = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2).to(device).eval()
    m16 = copy.deepcopy(m32).half().eval()
    return {"fp32": m32, "fp16": m16}


def make_inputs(batch_size, seq_len, seed, device):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(1000, 30000, (batch_size, seq_len), generator=g).to(device)
    return ids, torch.ones_like(ids)


def run_loop(model, ids, mask, seconds, check_every=10):
    n_batches = 0
    start = time.perf_counter()
    with torch.inference_mode():
        while True:
            for _ in range(check_every):
                model(input_ids=ids, attention_mask=mask)
                n_batches += 1
            torch.cuda.synchronize()
            if time.perf_counter() - start >= seconds:
                return n_batches


def measure_idle(gpu, seconds):
    torch.cuda.synchronize()
    time.sleep(2)
    e0, t0 = gpu.energy_j(), time.perf_counter()
    time.sleep(seconds)
    e1, t1 = gpu.energy_j(), time.perf_counter()
    return (e1 - e0) / (t1 - t0)


def timed_run(gpu, model, ids, mask, seconds, interval, use_codecarbon):
    tracker = None
    if use_codecarbon:
        try:
            from codecarbon import EmissionsTracker
            tracker = EmissionsTracker(project_name="gpu-energy", measure_power_secs=1,
                                       save_to_file=False, log_level="error")
            tracker.start()
        except Exception as err:
            print("  [warn] CodeCarbon failed to start:", err)
            tracker = None

    sampler = PowerSampler(gpu, interval)
    torch.cuda.synchronize()
    temp0 = gpu.temp_c()
    sampler.start()
    e0 = gpu.energy_j()
    t0 = time.perf_counter()
    n_batches = run_loop(model, ids, mask, seconds)
    torch.cuda.synchronize()
    e1 = gpu.energy_j()
    t1 = time.perf_counter()
    sampled = sampler.stop()
    temp1, clock1 = gpu.temp_c(), gpu.sm_clock_mhz()

    cc_kwh = cc_gpu_kwh = cc_dur = None
    if tracker is not None:
        try:
            tracker.stop()
            data = tracker.final_emissions_data
            cc_kwh = getattr(data, "energy_consumed", None)
            cc_gpu_kwh = getattr(data, "gpu_energy", None)
            cc_dur = getattr(data, "duration", None)
        except Exception as err:
            print("  [warn] CodeCarbon failed to stop:", err)

    return {
        "n_batches": n_batches, "duration_s": t1 - t0,
        "energy_total_J": e1 - e0, "energy_sampled_J": sampled,
        "temp_start_C": temp0, "temp_end_C": temp1, "sm_clock_end_MHz": clock1,
        "codecarbon_energy_kWh": cc_kwh,
        "codecarbon_gpu_energy_kWh": cc_gpu_kwh,
        "codecarbon_duration_s": cc_dur,
    }


FIELDS = [
    "run_id", "timestamp_utc", "precision", "batch_size", "repeat", "seq_len",
    "n_requests", "n_batches", "duration_s", "throughput_req_s", "latency_ms_per_batch",
    "energy_total_J", "avg_power_W", "p_idle_start_W", "energy_net_J",
    "energy_per_request_J", "energy_per_1k_tokens_J", "energy_sampled_J",
    "sampled_vs_counter_pct", "tdp_W", "energy_tdp_per_request_J",
    "temp_start_C", "temp_end_C", "sm_clock_end_MHz",
    "codecarbon_energy_kWh", "codecarbon_gpu_energy_kWh", "codecarbon_duration_s",
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--quick", action="store_true", help="short smoke test; not paper data")
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8, 32])
    p.add_argument("--precisions", nargs="+", default=["fp32", "fp16"], choices=["fp32", "fp16"])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--min-seconds", type=float, default=30)
    p.add_argument("--warmup-seconds", type=float, default=20)
    p.add_argument("--idle-seconds", type=float, default=120, help="use 300 for the final run")
    p.add_argument("--rest-seconds", type=float, default=5)
    p.add_argument("--sample-interval", type=float, default=0.1)
    p.add_argument("--tdp-watts", type=float, default=70.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gpu-index", type=int, default=0)
    p.add_argument("--codecarbon", action="store_true",
                   help="also record CodeCarbon estimates")
    p.add_argument("--out", default="results.csv")
    args = p.parse_args()
    if args.quick:
        args.repeats, args.min_seconds, args.warmup_seconds = 1, 5, 3
        args.idle_seconds, args.rest_seconds = 10, 1
    return args


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("No CUDA GPU found.")
    torch.cuda.set_device(args.gpu_index)
    gpu = Gpu(args.gpu_index)
    if args.selftest:
        sys.exit(selftest(gpu))
    try:
        gpu.energy_j()
    except pynvml.NVMLError as err:
        sys.exit("NVML energy counter unavailable: %s" % err)

    import transformers
    device = torch.device("cuda", args.gpu_index)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    print("Loading models ...")
    models = load_models(args.model, device)
    inputs = {bs: make_inputs(bs, args.seq_len, args.seed, device) for bs in args.batch_sizes}

    meta = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "args": vars(args),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "input_note": "synthetic random token ids of fixed length, fixed seed",
    }
    meta.update(gpu.info())
    meta.update(aws_metadata())
    meta_path = os.path.splitext(args.out)[0] + "_meta.json"

    print("GPU:", meta.get("gpu_name"), "| driver", meta.get("driver_version"),
          "| instance", meta.get("instance_type", "n/a"), "| region", meta.get("region", "n/a"))
    print("Measuring idle power for %.0f s ..." % args.idle_seconds)
    idle_start = measure_idle(gpu, args.idle_seconds)
    meta["idle_power_start_W"] = idle_start
    print("Idle power: %.2f W" % idle_start)

    order = list(itertools.product(args.precisions, args.batch_sizes, range(args.repeats)))
    random.Random(args.seed).shuffle(order)
    new_file = not os.path.exists(args.out)
    with open(args.out, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, (prec, bs, rep) in enumerate(order, 1):
            ids, mask = inputs[bs]
            model = models[prec]
            run_loop(model, ids, mask, args.warmup_seconds)
            r = timed_run(gpu, model, ids, mask, args.min_seconds,
                          args.sample_interval, args.codecarbon)
            n_req, dur = r["n_batches"] * bs, r["duration_s"]
            net = r["energy_total_J"] - idle_start * dur
            row = {
                "run_id": i, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "precision": prec, "batch_size": bs, "repeat": rep,
                "seq_len": args.seq_len, "n_requests": n_req, "n_batches": r["n_batches"],
                "duration_s": dur, "throughput_req_s": n_req / dur,
                "latency_ms_per_batch": 1000.0 * dur / r["n_batches"],
                "energy_total_J": r["energy_total_J"], "avg_power_W": r["energy_total_J"] / dur,
                "p_idle_start_W": idle_start, "energy_net_J": net,
                "energy_per_request_J": net / n_req,
                "energy_per_1k_tokens_J": net / (n_req * args.seq_len) * 1000.0,
                "energy_sampled_J": r["energy_sampled_J"],
                "sampled_vs_counter_pct": (
                    100.0 * (r["energy_sampled_J"] - r["energy_total_J"]) / r["energy_total_J"]
                    if r["energy_total_J"] and not math.isnan(r["energy_sampled_J"]) else ""),
                "tdp_W": args.tdp_watts,
                "energy_tdp_per_request_J": args.tdp_watts * dur / n_req,
                "temp_start_C": r["temp_start_C"], "temp_end_C": r["temp_end_C"],
                "sm_clock_end_MHz": r["sm_clock_end_MHz"],
                "codecarbon_energy_kWh": r["codecarbon_energy_kWh"],
                "codecarbon_gpu_energy_kWh": r["codecarbon_gpu_energy_kWh"],
                "codecarbon_duration_s": r["codecarbon_duration_s"],
            }
            writer.writerow(row)
            f.flush()
            print("[%d/%d] %s batch=%-2d rep=%d %.4f J/request %.0f W %.0f req/s %d C"
                  % (i, len(order), prec, bs, rep, row["energy_per_request_J"],
                     row["avg_power_W"], row["throughput_req_s"], row["temp_end_C"]))
            time.sleep(args.rest_seconds)

    print("Measuring idle power again for %.0f s ..." % args.idle_seconds)
    idle_end = measure_idle(gpu, args.idle_seconds)
    meta["idle_power_end_W"] = idle_end
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    with open(meta_path, "w") as mf:
        json.dump(meta, mf, indent=2)
    drift = 100.0 * (idle_end - idle_start) / idle_start if idle_start else float("nan")
    print("Idle power start %.2f W, end %.2f W (drift %+.1f%%). Metadata: %s"
          % (idle_start, idle_end, drift, meta_path))
    print("Done. Results: %s" % args.out)
    print("Note: energy_net_J uses start idle power; analyse with mean start/end idle power.")


if __name__ == "__main__":
    main()
