# Measuring the Energy Cost of Cloud GPU Inference

**Direct Power Measurement Versus Provider Carbon Dashboards**

This public repository contains the benchmark implementation, selected-column experiment datasets, experiment metadata, AWS monthly emissions row, and a research note for the study of DistilBERT inference energy on an NVIDIA Tesla T4 hosted on AWS EC2 (`g4dn.xlarge`, region `ap-south-1`).

## Research summary

The experiment measures GPU-board energy using NVML's cumulative energy counter. It compares batch sizes 1, 8, and 32 under FP32 and FP16 precision, with five repeats per configuration in the primary pass. A separate secondary pass supports comparisons with CodeCarbon and utilization-based estimates.

Headline results reported in the manuscript:

- Gross energy per request ranges from 0.0432 J (FP16, batch 8) to 0.2867 J (FP32, batch 1).
- FP16 reduces energy per request by 43.3% at batch size 1 and 77.7–79.5% at batch sizes 8 and 32.
- The AWS October 2026 Amazon EC2/Mumbai row reports 0.000267 MTCO2e location-based and 0.000048 MTCO2e market-based emissions.

## Repository layout

- `gpu_energy_bench.py` — NVML cumulative energy benchmark
- `data/` — selected-column CSVs for the 30 primary and 18 secondary runs, metadata, and AWS EC2/Mumbai emissions row
- `figures/results_overview.svg` — vector overview of the reported energy, power, emissions, and AWS dashboard values
- `docs/research_note.md` — methods, headline results, interpretation, and limitations

## Recorded environment

- AWS EC2 `g4dn.xlarge`, 4 vCPU, 16 GiB RAM; Mumbai region `ap-south-1`
- NVIDIA Tesla T4 GPU (70 W TDP)
- Amazon Linux 2023; NVIDIA driver 595.91.07; CUDA 13.0
- Python 3.13.15; PyTorch 2.14.1+cu130; Transformers 5.20.2
- Model: `distilbert-base-uncased`, with randomly initialized sequence-classification head
- Inputs: synthetic token-ID sequences of length 128, generated with a fixed seed

## Run the benchmark

Run on a compatible NVIDIA GPU with NVML cumulative energy-counter support. Install a PyTorch build compatible with your CUDA environment using the official instructions at <https://pytorch.org/get-started/locally/>, then:

```bash
python -m pip install pynvml transformers
nvidia-smi
python gpu_energy_bench.py --selftest
python gpu_energy_bench.py --quick  # smoke test only; not paper data
python gpu_energy_bench.py          # full experiment
```

The default run uses batch sizes 1, 8, and 32; FP32 and FP16; five repeats; sequence length 128; 20 seconds of warm-up; and a minimum 30-second timed interval. The full run incurs cloud compute charges. See `python gpu_energy_bench.py --help` for options.

## Data interpretation

See [data/README.md](data/README.md). The CSVs are selected-column exports that retain all run records, not the full diagnostic-column originals. The 30 primary runs and 18 secondary CodeCarbon runs are separate experiments and must not be pooled. All timestamps are UTC.

The AWS monthly emissions row is aggregated by service and region; it cannot be attributed to the measured instance or inference workload. NVML cumulative energy and sampled power integration use the same GPU sensing system, so the latter is a consistency cross-check rather than independent external-meter calibration.

## Limitations

This study uses one instance type, GPU, model architecture, input length, and synthetic input. CPU and memory contributions estimated by CodeCarbon were not independently metered. The illustrative carbon conversion uses an annual national grid factor and PUE 1.0; it is not a time-matched marginal-emissions estimate or a full lifecycle assessment.

## Citation

Harina Maveer Kumar, “Measuring the Energy Cost of Cloud GPU Inference: Direct Power Measurement Versus Provider Carbon Dashboards,” IEEE-format manuscript, 2026.

## Licensing

No software or dataset license has been assigned. Please confirm rights and terms for all materials before redistribution or derivative use.


## Author contact

**Harina Maveer Kumar**  
Department of Computer Science and Engineering, SRM Institute of Science and Technology, Tiruchirappalli, India  
Email: [harinaatde@gmail.com](mailto:harinaatde@gmail.com)
