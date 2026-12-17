# Measuring the Energy Cost of Cloud GPU Inference

**Direct Power Measurement Versus Provider Carbon Dashboards**

This repository contains the benchmark implementation, experiment outputs, metadata, figures, and IEEE-format paper for a study of DistilBERT inference energy on an NVIDIA Tesla T4 hosted on AWS EC2 (`g4dn.xlarge`, `ap-south-1`).

## Research summary

The experiment measures GPU-board energy using NVML's cumulative energy counter. It compares batch sizes 1, 8, and 32 under FP32 and FP16 precision, with five repeats per configuration in the primary measurement pass. A separate secondary pass supports comparisons with CodeCarbon and utilization-based estimates. The AWS carbon dashboard data is a monthly service-and-region aggregate; it is not attributable to the benchmark instance or inference workload.

Headline results reported in the paper:
- Gross energy per request ranges from 0.0432 J (FP16, batch 8) to 0.2867 J (FP32, batch 1).
- FP16 reduces energy per request by 43.3% at batch size 1 and 77.7–79.5% at batch sizes 8 and 32.
- The AWS October 2026 EC2/Mumbai dashboard row reports 0.000267 MTCO2e (location-based) and 0.000048 MTCO2e (market-based).

## Repository layout

- `gpu_energy_bench.py` — NVML energy benchmark implementation
- `data/` — primary and secondary run CSVs, metadata, and EC2/Mumbai carbon row
- `figures/` — experimental pipeline, results plots, and AWS dashboard screenshots
- `docs/` — IEEE-format paper PDF and LaTeX source

## Recorded experiment environment

- AWS EC2 `g4dn.xlarge`, 4 vCPU, 16 GiB RAM; region `ap-south-1` (Mumbai)
- NVIDIA Tesla T4 GPU (70 W TDP)
- Amazon Linux 2023; NVIDIA driver 595.91.07; CUDA 13.0
- Python 3.13.15; PyTorch 2.14.1+cu130; Transformers 5.20.2
- `distilbert-base-uncased`, with a randomly initialized classification head

Inputs are synthetic token-ID sequences of fixed length 128, generated with a fixed seed. This is a controlled inference workload, not a fine-tuned production model evaluation.

## Running the benchmark

Run on a supported NVIDIA GPU with NVML cumulative energy-counter support. Install compatible PyTorch/CUDA packages for your platform, then:

```bash
python -m pip install pynvml transformers
nvidia-smi
python gpu_energy_bench.py --quick  # smoke test only; not for paper results
python gpu_energy_bench.py          # full benchmark
```

Install PyTorch from the official instructions for your CUDA environment: <https://pytorch.org/get-started/locally/>. The full run incurs cloud compute charges. The default run uses batch sizes 1, 8, and 32; FP32 and FP16; five repeats; sequence length 128; 20 seconds warm-up; and a minimum 30-second timed interval per run. Results are written to `results_aws_t4.csv` in the working directory with metadata alongside it. Review `python gpu_energy_bench.py --help` for options.

## Data interpretation and limitations

- `data/results_aws_t4.csv` contains 30 primary runs (five repeats for each of six configurations).
- `data/results_aws_t4_codecarbon.csv` is a separate secondary pass (three repeats/configuration); do not pool it with primary results.
- `data/aws_ec2_mumbai_carbon_oct2026.csv` is a monthly service-and-region aggregate, not instance- or workload-level attribution.
- NVML cumulative energy and sampled power integration use the same GPU sensing system; sampled power is a consistency cross-check, not independent external-meter calibration.
- Results use one instance type, GPU, model architecture, input length, and synthetic inputs. CPU and memory contributions estimated by CodeCarbon were not independently metered.
- Illustrative carbon conversion uses the CEA FY 2025–26 all-India weighted-average factor and PUE 1.0; it is not a time-matched marginal-emissions estimate or a full lifecycle assessment.

## Citation

Harina Maveer Kumar, “Measuring the Energy Cost of Cloud GPU Inference: Direct Power Measurement Versus Provider Carbon Dashboards,” IEEE-format manuscript, 2026.

A DOI or archival citation can be added after publication.

## Data and privacy

The published metadata omits the availability-zone field. No AWS credentials, access keys, account identifiers, or personal account details are intentionally included. Please inspect all artifacts for accidental disclosure before reuse.

## License

No software or data license has been assigned. Rights and licensing should be reviewed before reuse or redistribution.
