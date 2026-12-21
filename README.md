# PtychoGrad

**Mixed-state electron ptychography in PyTorch**

[Run the notebook](notebooks/Run_PtychoGrad.ipynb) · [Notebook settings](#notebook-settings) · [Example configuration](config_sample.yaml)

PtychoGrad estimates the complex transmission of a specimen and the illuminating probe from overlapping 4D-STEM diffraction measurements. It uses a single-slice PyTorch forward model with fractional probe translations. Each full pass accumulates gradients over all mini-batches and applies one Adam update.

The included example reconstructs a **10 × 10 scan of MoS₂** on a CPU. It runs offline after installation. The [four full scans](#full-scans) are optional.

![CPU example after ten passes showing object amplitude, phase, probe amplitude, loss, mode power and scan positions](docs/sample_run.png)

*Output from the bundled 100-pattern example. The scan covers the centre of the original object grid. Only this small region is well illuminated.*

## What this version does

PtychoGrad v0.8.5 is the standalone reconstruction engine from the V8 research project. It reads prepared diffraction data, fits a complex object and one or more probe modes, and exports the arrays and run history. It also supports preparation of MATLAB and EMPAD measurements. Simulation, publication-specific experiment drivers and ground-truth scoring are outside this release.

The update rule is fixed. A batch contains the patterns processed together in memory. One pass visits all scan positions, weights each batch loss by its share of the scan, clips the accumulated gradients and takes one Adam step. The intensity loss uses the squared mean measured intensity of each batch as its denominator. Changing the batch size can therefore change the loss weights. It does not change the number of Adam steps per pass.

## Quick start

Use Python 3.12 and run the commands from the project root. An existing V8 environment with a suitable PyTorch build can be reused. For a new environment, choose the commands for your platform.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv\Scripts\python.exe -m jupyterlab notebooks/Run_PtychoGrad.ipynb
```

**Linux x86-64**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-notebook.txt
python -m jupyterlab notebooks/Run_PtychoGrad.ipynb
```

Choose **Run All** in JupyterLab. The notebook uses the Python interpreter of the active kernel, creates a timestamped directory under `outputs/` and displays the final figure. Select the same environment if opening it in VS Code.

For GPU runs, install a CUDA-enabled PyTorch build compatible with your machine before installing the remaining dependencies. Confirm that `python -c "import torch; print(torch.cuda.is_available())"` prints `True`. The full presets request CUDA explicitly. Set `DEVICE = "cpu"` or `"auto"` in the notebook to override them.

## Notebook settings

Edit the variables in step 2, then run that cell and the remaining cells in order. To repeat a run with the same settings, leave `OUTPUT_DIR` empty and start at step 3.

| Variable | How to use it |
| --- | --- |
| `DATASET` | Use `"SAMPLE"` for the bundled example or select `"A"`, `"B"`, `"C"` or `"D"` for a full scan. |
| `CUSTOM_CONFIG` | Supply a YAML path to override the dataset selector and skip the preset download. Relative paths inside the YAML are resolved from its directory. |
| `DEVICE` | Keep `None` to use the YAML setting or choose `"cpu"`, `"cuda"` or `"auto"`. |
| `EPOCHS` | Keep `None` for the configured number of passes. Use `1` for a quick check of a full scan. |
| `BATCH_SIZE` | Keep `None` for the configured batch size. Reduce it if memory is limited. |
| `DOWNLOAD_MISSING` | Use `False` to require a local copy of the selected full scan. |
| `OUTPUT_DIR` | Leave this empty for a timestamped directory under `outputs/` or specify a new or empty directory. |

## Command line

The CLI needs only [requirements.txt](requirements.txt). Use the active environment's Python for these commands. In PowerShell you can replace `python` with `.\.venv\Scripts\python.exe`.

```bash
python run_platform.py demo
python run_platform.py reconstruct --config config_sample.yaml --show-settings
python run_platform.py reconstruct --config config_sample.yaml
python -m unittest discover -s tests -v
```

The demo checks the loss and four gradients. The sample reconstruction performs ten complete passes with two modes and 25 patterns per batch. Its output goes to `outputs/sample/`. To repeat it, append `--output-dir outputs/sample_02` or choose another new directory. PtychoGrad refuses to overwrite an existing run.

The sample takes scan rows and columns 25 through 34 (zero-based) of B. It preserves the original 124 × 124 detector, object grid and scan coordinates. Only the central region is well illuminated. Use this small scan to check the workflow, and a full scan to inspect the larger field of view.

## Full scans

Each preset uses 3,600 diffraction patterns, 200 passes, a batch size of 100, seed 0 and fixed scan positions.

| Key | Input | Modes | Size | Configuration |
| --- | --- | ---: | ---: | --- |
| A | Coherent MoS₂ | 1 | 223 MB | [A](config_abtem_a_v0.8.5_200pass_timed.yaml) |
| B | Partially coherent MoS₂ | 2 | 205 MB | [B](config_abtem_b_v0.8.5_200pass_timed.yaml) |
| C | Partially coherent MoS₂ with noise and background | 2 | 201 MB | [C](config_abtem_c_v0.8.5_200pass_timed.yaml) |
| D | Graphene with synthetic amplitude contrast | 1 | 204 MB | [D](config_abtem_graphene_complex_v0.8.5.yaml) |

In step 2 of the notebook, set `DATASET` to a key. Step 3 verifies a local NPZ or downloads just that file. Set `DOWNLOAD_MISSING = False` to work offline. Existing full NPZs can be copied into `data/` using the filenames in [download_data.py](download_data.py). The helper checks the file length and SHA-256 against the [original data revision](https://github.com/maxzhang316/V8/tree/f1899f41b5a0e7e09ab9927c0164beeae9b5ceb3/data). Git LFS pointer files contain no measurements. Full downloads depend on the original V8 data repository remaining accessible. The small example is included directly in this repository and requires no Git LFS setup.

To try one complete scan of B on CPU from the CLI, run

```bash
python download_data.py B
python run_platform.py reconstruct --config config_abtem_b_v0.8.5_200pass_timed.yaml --device cpu --epochs 1 --output-dir outputs/B_cpu_01
```

For the original 200-pass B configuration on CUDA, run

```bash
python run_platform.py reconstruct --config config_abtem_b_v0.8.5_200pass_timed.yaml
```

YAML paths are relative to the YAML file. Command-line paths are relative to the current working directory. Override settings with `--epochs`, `--batch-size`, `--seed`, `--modes`, `--probe-mode-init-power`, `--probe-c10-a`, `--device` and `--output-dir`. Multiple modes require positive secondary-mode power. For example, to change A or D from one mode to two, pass both `--modes 2` and `--probe-mode-init-power 0.02`.

The standard `hermite` initialiser assigns the specified power ratio to **each** additional mode relative to the primary mode. Increasing the number of modes changes the total initial power fraction in the secondary modes. Use at most six modes with this initialiser. Beyond that, the polynomial candidates become linearly dependent or repeat. The supplied presets use one or two modes.

## Your own measurements

Copy [config_sample.yaml](config_sample.yaml), change `data.prepared_npz_path`, detector shape, probe parameters and output directory, then point `CUSTOM_CONFIG` in the notebook to the copy. This bypasses the preset downloader. The prepared NPZ must provide the following arrays.

| Key | Contract |
| --- | --- |
| `measured_intensity` | Finite, nonnegative real array of shape [N, H, W] with a square detector and nonzero signal |
| `scan_positions` | Continuous object-patch top-left coordinates [N, 2] in [y, x] pixel order |
| `crop_positions` | Integer patch origins [N, 2] within the object grid |
| `probe_pos_shifts` | Fractional translations [N, 2] satisfying `scan_positions = crop_positions + probe_pos_shifts` within 0.0001 pixel |
| `metadata_json` | Scalar JSON string with `recommended_object_shape`, `dx_angstrom_per_object_pixel`, `fitRBF_px`, `scan_step_object_pixels` and `pos_scan_rand_std_px` |

The reconstruction uses the probe voltage and convergence angle in the YAML and checks them against the metadata when present. Optional `incident_probe_power` sets the power target. Otherwise PtychoGrad uses the mean integrated measurement. Ground truth is optional.

For MATLAB and EMPAD raw data, `python run_platform.py prepare --config your_raw_config.yaml` requires source-specific settings. See [the two working examples in test_prepare](tests/test_v8.py) for the input layouts and [experimental_data.py](experimental_data.py) for the processing options.

## Outputs

| Path inside a run | Contents |
| --- | --- |
| `final/final_reconstruction_summary.png` | Object amplitude and phase, probe, loss and scan positions |
| `final/object_complex.npy`, `final/probe.npy`, `final/positions.npy` | Complex object, probe components and continuous scan coordinates |
| `history.csv`, `final/summary.json` | Per-pass measurements and selected iteration |
| `checkpoints/` | PyTorch and HDF5 snapshots |
| `run_info.json`, `config_snapshot.yaml`, `timing_summary.json` | Status, effective settings, input hash, original YAML and timings |

The logged loss precedes each update. The saved arrays include the selected update. Use runs whose status is `complete`. Runtime records can include local paths. The project ignores generated outputs and full-size data files in Git.

## Implementation

[forward_model.py](forward_model.py) gathers object patches and translates probe modes with Fourier shifts. The detector intensity is the incoherent sum of squared magnitudes after an orthonormal FFT. [reconstruction.py](reconstruction.py) optimises the amplitude, phase and probe. [constraints.py](constraints.py) applies projections. [output_manager.py](output_manager.py) writes results. [v8_common.py](v8_common.py) validates inputs and records runs.

## Reproducibility

Internal module names such as `v8_common.py` and the original archive filenames are retained for compatibility. Use `python run_platform.py --version` to check the engine version. To identify a run, keep the repository URL alongside `run_info.json`, which records the input hash, effective configuration and Git commit when available.

This standalone edition preserves the V8 v0.8.5 reconstruction from [revision f1899f4](https://github.com/maxzhang316/V8/commit/f1899f41b5a0e7e09ab9927c0164beeae9b5ceb3). The standalone CPU checks for this edition used Python 3.12, PyTorch 2.14.0+cpu, NumPy 2.3.5, SciPy 1.17.0, h5py 3.16.0, Matplotlib 3.10.8 and PyYAML 6.0.3.
