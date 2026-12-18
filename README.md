# Measuring the Energy Cost of Cloud GPU Inference

**Manuscript:** *Reconciling Device-Level Energy and Provider-Level Carbon Reporting for Cloud GPU Inference: A Tesla T4 Case Study*

This public repository contains the benchmark implementation, experiment exports, run-matched utilization summary, metadata, AWS EC2/Mumbai carbon row, and reproducibility summaries for a DistilBERT inference study on an NVIDIA Tesla T4 hosted by AWS EC2 (`g4dn.xlarge`, `ap-south-1`).

## Main findings

- Gross GPU-board energy ranged from 0.0432 J/request (FP16, batch 8) to 0.2867 J/request (FP32, batch 1).
- FP16 reduced energy per request by 43.3% at batch 1, 79.5% at batch 8, and 77.7% at batch 32.
- CodeCarbon's GPU component uses the same NVML measurement source as the device counter; its total estimate adds CPU and memory terms.
- The October 2026 AWS EC2/Mumbai report row is monthly service-and-region data, not instance- or workload-level attribution.

## Repository layout

- `gpu_energy_bench.py` — NVML cumulative-energy benchmark implementation
- `data/results_aws_t4_selected_columns.csv` — 30 primary runs (five repeats per configuration)
- `data/results_aws_t4_codecarbon_selected_columns.csv` — 18 separate secondary runs (three repeats per configuration)
- `data/utilization_per_secondary_run.csv` — per-run mean of one-second utilization samples matched to each timed secondary run, with sample counts
- `data/*meta.json` — recorded environment and run settings; availability-zone metadata is omitted
- `data/aws_ec2_mumbai_carbon_oct2026.csv` — selected Amazon EC2 / Mumbai monthly emissions row
- `analysis/` — summary tables, bootstrap intervals, and analysis script
- `figures/results_overview.svg` — vector overview of energy, power, illustrative emissions, and AWS dashboard totals
- `docs/research_note.md` — methods, interpretation, and limitations

The primary and secondary CSVs are selected-column exports of the instrument logs. Full diagnostic logs are retained by the author; the repository does not claim to contain the complete raw telemetry archive. The manuscript PDF is currently distributed separately from this repository.

## Recorded environment

- AWS EC2 `g4dn.xlarge`, 4 vCPU, 16 GiB RAM; Mumbai region `ap-south-1`
- NVIDIA Tesla T4 (70-W board-power limit)
- Amazon Linux 2023; NVIDIA driver 595.91.07; CUDA 13.0
- Python 3.13.15; PyTorch 2.14.1+cu130; Transformers 5.20.2
- `distilbert-base-uncased`, with a randomly initialized sequence-classification head
- Synthetic token-ID sequences of length 128, generated with a fixed seed

## Run the benchmark

Use a compatible NVIDIA GPU with NVML cumulative-energy-counter support. Install PyTorch from the [official installation instructions](https://pytorch.org/get-started/locally/), then:

```bash
python -m pip install pynvml transformers
nvidia-smi
python gpu_energy_bench.py --selftest
python gpu_energy_bench.py --quick  # smoke test only; not paper data
python gpu_energy_bench.py          # full experiment
```

The full run incurs cloud-compute charges. Defaults are five repeats, batch sizes 1/8/32, FP32/FP16, sequence length 128, a 20-second warm-up, and a minimum 30-second timed interval.

## Reproduce the tables

Install analysis dependencies and run:

```bash
python -m pip install numpy pandas scipy
python analysis/reproduce_tables.py
```

Primary and secondary runs are kept separate. Gross energy is calculated as `energy_total_J / n_requests`. The secondary utilisation summary is matched using each run's completion timestamp and duration. The analysis reports Student-t intervals for primary means and 100,000-resample percentile bootstrap intervals for paired configuration comparisons.

## Limitations

This is a bounded case study using one instance type, one GPU, one model architecture, one sequence length, and synthetic inputs. CPU and memory contributions estimated by CodeCarbon were not independently metered. NVML's counter and sampled-power integration use the same GPU sensing system, so the latter is not independent meter calibration. The CEA grid factor is an annual national average and PUE is set to 1.0 for the GPU-board boundary; neither is a full lifecycle estimate.

## Citation and author

Harina Maveer Kumar, “Reconciling Device-Level Energy and Provider-Level Carbon Reporting for Cloud GPU Inference: A Tesla T4 Case Study,” IEEE-format manuscript, 2026.

Email: [harinaatde@gmail.com](mailto:harinaatde@gmail.com)

## Licensing

No software or data license has been assigned. Review the terms of the included tools and source data before reuse or redistribution.
