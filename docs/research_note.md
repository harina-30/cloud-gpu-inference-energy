# Research note

## Scope

This is a controlled case study of GPU-board energy for `distilbert-base-uncased` inference on one AWS EC2 `g4dn.xlarge` instance with an NVIDIA Tesla T4 in `ap-south-1`. It does not propose a new energy estimator or claim generality beyond the measured setup.

## Experiment

The primary pass contains 30 runs: five repeats for each of three batch sizes (1, 8, 32) under FP32 and FP16. GPU-board energy is measured using the NVML cumulative energy counter before and after the timed inference loop. The separate estimator pass contains 18 runs: three repeats per configuration, with CodeCarbon measurements and one-second GPU-utilization samples. The two passes are analysed separately.

The model uses a randomly initialized sequence-classification head and synthetic token IDs of sequence length 128. Model loading and input preparation are excluded from the timed interval. GPU-board energy does not include CPU, memory, network, cooling, or facility energy.

## Main findings

Gross energy per request ranges from 0.0432 J (FP16, batch 8) to 0.2867 J (FP32, batch 1). FP16 reduces energy per request by 43.3% at batch 1, 79.5% at batch 8, and 77.7% at batch 32. Increasing FP16 batch size from 8 to 32 raises energy per request by about 0.78%, with only about 0.34% more mean throughput in this workload.

The fixed 70-W board-power baseline is close for saturated configurations but overestimates the partially utilized FP16 batch-1 case. CodeCarbon's GPU component uses the same NVML source as the direct counter, so agreement is not independent sensor validation. CodeCarbon's total adds CPU and memory estimates that were not independently metered. CCF output depends on its idle/full-load coefficients and the utilization input.

The October 2026 AWS Sustainability row for EC2 in Mumbai reports 0.000267 MTCO2e location-based and 0.000048 MTCO2e market-based emissions. This is a monthly service-and-region aggregate, not a per-instance or per-workload record.

## Limitations

The experiment uses one GPU, one model, one sequence length, and synthetic inputs. No independent external power meter was used. The CEA grid factor is an annual national average and PUE is fixed at 1.0 for the GPU-board carbon conversion. Wider claims require additional GPU types, realistic request traces, independently calibrated energy measurement, and finer-grained workload attribution.
