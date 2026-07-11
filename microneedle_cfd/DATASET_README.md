# Comprehensive Microneedle CFD Dataset

This dataset contains systematic CFD simulations of tapered microneedle cross-sections with varying geometry, flow conditions, and turbulence models for Physics-Informed Neural Network (PINN) training.

## Dataset Structure

```
results/
├── laminar_L0.500_Db0.100_Dt0.020_U0.001_nu1.0e-06/     # Case directory
│   ├── metadata.json                                     # Case parameters & info
│   ├── VTK/                                              # All timestep VTK files
│   ├── 0/ 0.01/ 0.02/ ... 0.2/                          # OpenFOAM timestep dirs
│   └── system/ constant/                                 # OpenFOAM case files
├── kEpsilon_L1.000_Db0.200_Dt0.050_U0.01_nu5.0e-06/    # Another case
└── ...
```

## Parameter Space

### Geometric Parameters
- **Length (L)**: 0.5 - 2.0 mm (4 values)
- **Base diameter (D_base)**: 0.1 - 0.4 mm (4 values)  
- **Tip diameter (D_tip)**: 0.02 - 0.1 mm (4 values)
- **Taper ratio**: 0.05 - 1.0 (D_tip/D_base)

### Flow Conditions
- **Inlet velocity (U_inlet)**: 0.001 - 0.1 m/s (4 values)
- **Kinematic viscosity (nu)**: 1e-6 - 2e-5 m²/s (4 values)
- **Reynolds number range**: ~0.01 - 4000

### Turbulence Models
- **Laminar**: Direct Navier-Stokes (icoFoam)
- **k-ε**: Standard k-epsilon RANS model (simpleFoam)
- **k-ω SST**: Shear Stress Transport model (simpleFoam)

### Total Dataset Size
- **Total cases**: 4×4×4×4×4×3 = 3,072 simulations
- **Timesteps per case**: 20 (every 0.01s from 0 to 0.2s)
- **Total timesteps**: ~61,440 flow field snapshots

## Physical Significance

### Reynolds Number Regimes
- **Re < 1**: Stokes flow (viscous dominated)
- **1 < Re < 100**: Laminar flow with weak inertia
- **100 < Re < 2000**: Laminar flow with strong inertia
- **Re > 2000**: Transitional/turbulent flow

### Geometric Effects
- **High taper ratio**: Gradual area change, smooth acceleration
- **Low taper ratio**: Sharp area change, strong acceleration, potential separation
- **Length effect**: Entrance length development, friction losses

## Data Format

### metadata.json Structure
```json
{
  "geometry": {
    "L": 1.0,           // Length [mm]
    "D_base": 0.2,      // Base diameter [mm]
    "D_tip": 0.05       // Tip diameter [mm]
  },
  "flow_conditions": {
    "U_inlet": 0.01,    // Inlet velocity [m/s]
    "nu": 1e-6,         // Kinematic viscosity [m²/s]
    "Reynolds_number": 200.0
  },
  "turbulence_model": "laminar",
  "timesteps_available": [0.0, 0.01, 0.02, ..., 0.2],
  "mesh_info": {...}
}
```

### VTK File Contents
Each timestep contains:
- **Velocity field (U)**: 3-component vector [m/s]
- **Pressure field (p)**: Scalar [Pa]
- **Coordinates (X)**: Mesh node positions [m]
- **Additional fields**: For turbulent cases (k, ε, ω, nut)

## Usage Examples

### 1. Generate the Dataset
```bash
# In Docker container
python3 run_param_sweep.py | tee sweep.log
```

### 2. Analyze Dataset
```bash
# On host machine
python3 analyze_dataset.py
```

### 3. Load Specific Case
```python
import json
from pathlib import Path

# Load case metadata
case_dir = Path("results/laminar_L1.000_Db0.200_Dt0.050_U0.01_nu1.0e-06")
with open(case_dir / "metadata.json") as f:
    metadata = json.load(f)

print(f"Reynolds number: {metadata['flow_conditions']['Reynolds_number']}")
print(f"Available timesteps: {len(metadata['timesteps_available'])}")
```

### 4. Visualize Results
```python
import pyvista as pv

# Load final timestep
mesh = pv.read("results/case_name/VTK/case_name_20000/internal.vtu")

# Plot velocity magnitude
mesh.plot(scalars='U', component=None, show_edges=True)
```

## PINN Training Considerations

### Data Preprocessing
- **Normalization**: Scale coordinates by characteristic length (D_base)
- **Dimensionalization**: Use Reynolds and geometric parameters
- **Temporal sampling**: Include multiple timesteps for temporal losses

### Physics-Informed Losses
- **Continuity**: ∇·u = 0
- **Momentum**: ∂u/∂t + u·∇u = -∇p/ρ + ν∇²u
- **Boundary conditions**: No-slip walls, inlet velocity, outlet pressure

### Parameter Conditioning
- **Geometric parameters**: [L/D_base, D_tip/D_base]
- **Flow parameters**: [Re, U_inlet_normalized]
- **Turbulence regime**: One-hot encoding or separate models

## Dataset Quality Metrics

### Convergence Criteria
- **Residuals**: < 1e-5 for all equations
- **Mass conservation**: Global continuity error < 1e-6
- **Temporal stability**: Solution reaches steady state

### Mesh Quality
- **Cell count**: 40×10×1 = 400 cells per case
- **Aspect ratio**: < 5:1 in all regions
- **Skewness**: < 0.8 for all cells

## Citation

If you use this dataset in your research, please cite:
```
@dataset{microneedle_cfd_dataset_2025,
  title={Comprehensive CFD Dataset for Tapered Microneedle Cross-Sections},
  author={Your Name},
  year={2025},
  description={Systematic CFD simulations varying geometry, flow conditions, and turbulence models}
}
```

## Computational Requirements

### Generation Time
- **Per case**: ~2-5 minutes (depending on turbulence model)
- **Total dataset**: ~100-250 hours on single core
- **Recommended**: Parallel execution on HPC cluster

### Storage Requirements
- **Per case**: ~10-50 MB (depending on mesh density and timesteps)
- **Total dataset**: ~30-150 GB
- **Recommended**: High-speed SSD for analysis workflows 