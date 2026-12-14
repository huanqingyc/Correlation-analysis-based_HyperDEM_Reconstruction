# CAHR

This repository is both:

- a callable code library for detector error model (DEM) reconstruction
- an implementation of the paper *Reconstruction of detector error model for quantum error correction*

## Citation

Cheng Ye and Pan Zhang, Reconstruction of detector error model for quantum error correction,
*Chin. Phys. B* **35**, 070301 (2026).
doi: [10.1088/1674-1056/ae663a](https://doi.org/10.1088/1674-1056/ae663a)
(preprint: [arXiv:2606.16288](https://arxiv.org/abs/2606.16288))

## Setup

```bash
conda env create -f environment.yml
conda activate qec
```

The decoding step of the reproduction script additionally requires
[`stimbposd`](https://github.com/oscarhiggott/stimbposd):

```bash
pip install stimbposd
```

## Main APIs

- `experiments.run_correlation_analysis`
- `experiments.run_decode_from_files`
- `experiments.run_clique_timing`
- `inference_with_correlation_analysis.cal_multi_body_correlations`
- `decoding.create_dem_from_analysis`

Run Python from the repository root, or add the repository root to `PYTHONPATH`,
so that the modules can be imported.

## Reproduce Paper Data

The shell script `run_surface_color.sh` is used to reproduce the paper's surface-code
and color-code experiment data. By default it runs the correlation analysis and
decoding of the main text, together with the temporal-depth scaling of Appendix D:

```bash
./run_surface_color.sh
```

The threshold-sensitivity experiments of Appendix E use the same circuits with pruning
thresholds scaled to 1/2 and 3/2 of the reference values. Their reference column comes
from the default run, and no decoding is performed:

```bash
./run_surface_color.sh --threshold-sensitivity
```

The CPU time of the clique-search stage at different code distances (Appendix F) is
measured by the following command, with the seeds of the published run:

```bash
./run_surface_color.sh --clique-timing
```

Useful examples:

```bash
./run_surface_color.sh --surface --ca-only
./run_surface_color.sh --surface --decode-only
./run_surface_color.sh --color --ca-only
./run_surface_color.sh --color --decode-only
```

## Outputs

Results are written to:

```text
data/{code_task}_d{distance}r{rounds}/{shots_analysis}_{inference_eps}/
```

Typical files:

- `correlation.json`
- `correlation.txt`
- `ler.txt`

The clique-search timing table (Appendix F) is written to:

```text
data/{code_task}_clique_timing_r{rounds}/clique_timing.md
```

## License

[MIT](LICENSE)
