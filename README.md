# Microneedle PINN Design Optimization

Physics-Informed Neural Networks (PINNs) for microneedle fluid dynamics optimization, trained on a dataset of 523 OpenFOAM CFD simulations spanning the full microneedle geometry parameter space.

## Overview

Microneedle geometry (length, base diameter, tip diameter, taper ratio) significantly affects transdermal drug delivery efficiency. Running CFD simulations for each candidate design is computationally expensive. This project trains a PINN on existing CFD data to act as a fast surrogate model, enabling real-time design optimization without additional simulation runs.

The PINN solves the Navier-Stokes equations with physics-based loss terms, achieving 80%+ error reduction over a baseline MLP on velocity field prediction.

## Results

| Metric | Baseline | PINN | Improvement |
|--------|----------|------|-------------|
| U-velocity error | 0.29 | 0.058 | 80% |
| V-velocity error | 1.00 | 0.180 | 82% |

**Optimal design found:**
- Length: 0.519 mm, Base diameter: 0.112 mm, Tip diameter: 0.077 mm
- Taper ratio: 0.694, Flow efficiency: 27.35

## Dataset

523 OpenFOAM CFD cases across Re 5–40,000, multiple turbulence models, and the full geometry parameter space. Raw CFD outputs (~1.7GB) are not included in this repository — download links available on request. The processed dataset (`multi_geometry_dataset.npz`, 301KB) is included.

## Installation

```bash
git clone https://github.com/vedsmehta/pinns.git
cd pinns
pip install -r requirements.txt
```

For a minimal install (training only, no visualization):

```bash
pip install -r requirements-minimal.txt
```

## Usage

**Train single-geometry PINN:**
```bash
python navier.py mesh.read_data_fn=read_data_fn
```

**Train multi-geometry PINN (all 523 cases):**
```bash
python navier_multi_geo.py trainer.max_epochs=1000
```

**Run design optimization:**
```bash
python demo_optimization.py
```

**Validate a trained model:**
```bash
python model_validator.py
```

**Sensitivity analysis:**
```bash
python sensitivity_analysis.py
```

## Project Structure

```
pinns/
├── navier.py                   Single-geometry PINN (Navier-Stokes)
├── navier_multi_geo.py         Multi-geometry PINN training
├── design_optimizer.py         Multi-objective geometry optimization
├── demo_optimization.py        Optimization demo with pre-trained weights
├── cfd_data_processor.py       OpenFOAM output parser and dataset builder
├── model_validator.py          Validation against CFD ground truth
├── sensitivity_analysis.py     Sobol and local sensitivity analysis
├── universal_pinn.py           Generalized PINN architecture
├── api_server.py               Flask REST API for model inference
├── web_interface.py            Browser-based design tool
├── configs/                    Hydra training configuration
├── microneedle_cfd/            CFD pipeline (OpenFOAM sweep scripts)
│   ├── baseCase/               Parameterized OpenFOAM case template
│   ├── run_param_sweep.py      Automated geometry sweep runner
│   ├── analyze_dataset.py      Dataset quality analysis
│   └── training_data/          Processed flow field snapshots
├── batch_optimization/         OpenSCAD geometry exports
├── examples/navier_stokes/     Single-geometry training example
├── requirements.txt
└── requirements-minimal.txt
```

## License

MIT — see [LICENSE](LICENSE).
