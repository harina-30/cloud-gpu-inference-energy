# Data files

The CSV files in this directory are **selected-column exports** of the original instrument logs. They retain all run records and the most relevant columns for reviewing the measurements, but they do not include every diagnostic field from the original CSVs.

- `results_aws_t4_selected_columns.csv`: 30 primary runs; five repeats per precision/batch configuration. It contains run ID, timestamp, precision, batch size, repeat index, sequence length, request count, duration, cumulative energy delta, average board power, and sampled energy.
- `results_aws_t4_codecarbon_selected_columns.csv`: 18 secondary runs; three repeats per configuration. It additionally includes CodeCarbon total and GPU energy estimates. Do not pool these runs with the primary experiment.
- `results_aws_t4_meta.json` and `results_aws_t4_codecarbon_meta.json`: recorded environment, arguments, and idle-power observations. Availability-zone fields have been omitted from the public versions.
- `aws_ec2_mumbai_carbon_oct2026.csv`: the October 2026 Amazon EC2 / Asia Pacific (Mumbai) service-and-region aggregate row selected from the supplied export.

All timestamps are in UTC. Energy is in joules; power is in watts; CodeCarbon energy values are in kWh. The data do not establish workload-level attribution for the monthly AWS emissions value.