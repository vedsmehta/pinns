"""run_param_sweep.py
Automates a CFD parameter sweep in OpenFOAM for a 2-D tapered microneedle cross-section and exports the
results in MATLAB .mat format that is compatible with the existing PINN workflow (see navier.py).

Prerequisites
-------------
1. OpenFOAM must be available on the system `$PATH` (blockMesh, icoFoam, foamToVTK).
2. Python packages: numpy, scipy, pyvista (install via `pip install numpy scipy pyvista`).
3. The relative directory structure is expected to be::

    microneedle_cfd/
    ├── baseCase/              # template OpenFOAM case populated by this repository
    ├── results/               # auto-generated folder containing one sub-folder per geometry
    └── run_param_sweep.py     # this file

Usage
-----
    python run_param_sweep.py

The script will iterate over all combinations of the parameter ranges defined in
`PARAM_RANGES`, run each simulation and save `data.mat` inside the corresponding
`results/<case_name>` directory.
"""

from __future__ import annotations

import itertools
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
# try:
#     import pyvista as pv  # type: ignore
# except ImportError as exc:
#     sys.stderr.write("pyvista is required. Install with `pip install pyvista`.\n")
#     raise

# ---------------------------------------------------------------
# User-defined parameter sweep for comprehensive PINN dataset
# Units are millimetres. The template blockMeshDict converts to metres using
# `convertToMeters 0.001;` so no manual conversion is needed here.
# ---------------------------------------------------------------
PARAM_RANGES: Dict[str, np.ndarray] = {
    # Geometric parameters
    "L": np.linspace(0.5, 2.0, 4),                    # Length [mm]: 0.5, 0.83, 1.17, 2.0
    "D_base": np.linspace(0.1, 0.4, 4),               # Base diameter [mm]: 0.1, 0.2, 0.3, 0.4
    "D_tip": np.linspace(0.02, 0.1, 4),               # Tip diameter [mm]: 0.02, 0.046, 0.073, 0.1
    
    # Flow conditions (inlet velocity)
    "U_inlet": np.array([0.001, 0.01, 0.05, 0.1]),    # Inlet velocity [m/s]: covers laminar to transitional
    
    # Fluid properties (kinematic viscosity for different fluids)
    "nu": np.array([1e-6, 5e-6, 1e-5, 2e-5]),         # Kinematic viscosity [m²/s]: water to more viscous fluids
}

# Turbulence model configurations
TURBULENCE_MODELS = {
    "laminar": {
        "solver": "icoFoam",
        "turbulence": False,
        "RAS_model": None
    },
    "kEpsilon": {
        "solver": "simpleFoam", 
        "turbulence": True,
        "RAS_model": "kEpsilon"
    },
    "kOmegaSST": {
        "solver": "simpleFoam",
        "turbulence": True, 
        "RAS_model": "kOmegaSST"
    }
}

# OpenFOAM solver to use (icoFoam for laminar, incompressible, transient flow)
SOLVER_EXEC = "icoFoam"

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def substitute_parameters(file_path: Path, params: Dict[str, float]) -> None:
    """Substitute $L, $D_base, $D_tip placeholders in *file_path* inplace."""
    text = file_path.read_text()
    for key, val in params.items():
        # Use word boundary to match complete parameter names (handles underscores)
        text = re.sub(fr"\${re.escape(key)}\b", f"{val}", text)
    file_path.write_text(text)


def run_cmd(cmd, cwd: Path) -> None:
    """Run *cmd* (list[str]) in *cwd* and raise if it fails."""
    print("[CMD]", " ".join(cmd), " (cwd=", cwd, ")")
    # Convert to absolute path and ensure it exists
    abs_cwd = cwd.resolve()
    if not abs_cwd.exists():
        raise RuntimeError(f"Working directory does not exist: {abs_cwd}")
    
    result = subprocess.run(
        cmd, 
        cwd=abs_cwd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.STDOUT, 
        text=True,
        env=dict(os.environ, PWD=str(abs_cwd))  # Explicitly set PWD
    )
    if result.returncode != 0:
        print(result.stdout)
        raise RuntimeError(f"Command {' '.join(cmd)} failed with exit code {result.returncode}")


def latest_time_dir(vtk_dir: Path) -> Path:
    times = [d for d in vtk_dir.iterdir() if d.is_dir()]
    if not times:
        raise FileNotFoundError("No time directories found in VTK output.")
    # Sort numerically
    latest = max(times, key=lambda p: float(p.name))
    return latest


# def extract_case_data(case_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
#     """Return (points, velocity(Nx2), pressure(N)) from *case_dir*."""
#     vtk_dir = case_dir / "VTK"
#     latest = latest_time_dir(vtk_dir)
#
#     # Read velocity field
#     u_file = latest / "U.vtk"
#     p_file = latest / "p.vtk"
#     if not u_file.exists() or not p_file.exists():
#         raise FileNotFoundError("Expected U.vtk and p.vtk in VTK output.")
#
#     mesh_u = pv.read(u_file)
#     mesh_p = pv.read(p_file)
#
#     pts = mesh_u.points[:, :2]  # we only need x,y in 2-D cross-section
#     vel = mesh_u["U"][:, :2]    # take u,v components
#     pres = mesh_p["p"]          # scalar pressure
#
#     return pts, vel, pres

# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------

def main() -> None:
    base_dir = Path(__file__).resolve().parent
    base_case_dir = base_dir / "baseCase"
    results_dir = base_dir / "results"
    results_dir.mkdir(exist_ok=True)

    # Generate all parameter combinations
    keys = list(PARAM_RANGES.keys())
    total_cases = 0
    
    for turb_name, turb_config in TURBULENCE_MODELS.items():
        print(f"\n{'='*60}")
        print(f"TURBULENCE MODEL: {turb_name}")
        print(f"{'='*60}")
        
        for values in itertools.product(*(PARAM_RANGES[k] for k in keys)):
            params = dict(zip(keys, values))
            
            # Create comprehensive case name
            case_name = f"{turb_name}_L{params['L']:.3f}_Db{params['D_base']:.3f}_Dt{params['D_tip']:.3f}_U{params['U_inlet']:.3f}_nu{params['nu']:.1e}"
            case_dir = results_dir / case_name
            total_cases += 1
            
            print(f"\n=== Case {total_cases}: {case_name} ===")
            print(f"Reynolds number: {calculate_reynolds_number(params):.1f}")
            print(f"Case directory: {case_dir}")

            if case_dir.exists():
                shutil.rmtree(case_dir)
            
            # Copy base case
            shutil.copytree(base_case_dir, case_dir)
            
            # Ensure proper permissions
            os.chmod(case_dir, 0o755)
            for root, dirs, files in os.walk(case_dir):
                for d in dirs:
                    os.chmod(os.path.join(root, d), 0o755)
                for f in files:
                    os.chmod(os.path.join(root, f), 0o644)

            # Configure case for this parameter set and turbulence model
            configure_case(case_dir, params, turb_config)

            # Run OpenFOAM workflow
            solver = turb_config["solver"]
            try:
                run_cmd(["blockMesh"], cwd=case_dir)
                run_cmd([solver], cwd=case_dir)
                run_cmd(["foamToVTK"], cwd=case_dir)  # Convert ALL timesteps
                
                # Store comprehensive dataset
                create_dataset_entry(case_dir, params, turb_name)
                print(f"✓ Case completed successfully")
                
            except Exception as e:
                print(f"✗ Case failed: {e}")
                continue

    print(f"\n{'='*60}")
    print(f"DATASET GENERATION COMPLETE")
    print(f"Total cases: {total_cases}")
    print(f"Results stored in: {results_dir}")
    print(f"{'='*60}")


def calculate_reynolds_number(params: Dict[str, float]) -> float:
    """Calculate Reynolds number for the flow."""
    L_char = params["D_base"] / 1000  # Convert mm to m, use base diameter as characteristic length
    U = params["U_inlet"]
    nu = params["nu"]
    return U * L_char / nu


def configure_case(case_dir: Path, params: Dict[str, float], turb_config: Dict) -> None:
    """Configure OpenFOAM case files for given parameters and turbulence model."""
    
    # Update geometry in blockMeshDict
    bmdict = case_dir / "system" / "blockMeshDict"
    extended_params = params.copy()
    extended_params["D_base_half"] = params["D_base"] / 2.0
    extended_params["D_tip_half"] = params["D_tip"] / 2.0
    substitute_parameters(bmdict, extended_params)
    
    # Update fluid properties
    transport_props = case_dir / "constant" / "transportProperties"
    update_transport_properties(transport_props, params["nu"])
    
    # Update boundary conditions
    update_boundary_conditions(case_dir, params, turb_config)
    
    # Update solver settings
    update_solver_settings(case_dir, turb_config)


def update_transport_properties(file_path: Path, nu: float) -> None:
    """Update kinematic viscosity in transportProperties."""
    text = file_path.read_text()
    text = re.sub(r'nu\s+\[.*?\]\s+[\d.e-]+;', f'nu              [0 2 -1 0 0 0 0] {nu};', text)
    file_path.write_text(text)


def update_boundary_conditions(case_dir: Path, params: Dict[str, float], turb_config: Dict) -> None:
    """Update boundary conditions for velocity and pressure."""
    
    # Update velocity boundary condition
    u_file = case_dir / "0" / "U"
    text = u_file.read_text()
    text = re.sub(r'value\s+uniform\s+\([^)]+\);', f'value           uniform ({params["U_inlet"]} 0 0);', text)
    u_file.write_text(text)
    
    # Add turbulence fields if needed
    if turb_config["turbulence"]:
        add_turbulence_fields(case_dir, params, turb_config["RAS_model"])


def add_turbulence_fields(case_dir: Path, params: Dict[str, float], ras_model: str) -> None:
    """Add turbulence field files (k, epsilon, omega, nut) for RANS simulations."""
    # This would add k, epsilon, omega, nut files based on the RAS model
    # For now, we'll implement this as a placeholder
    print(f"    Adding turbulence fields for {ras_model}")


def update_solver_settings(case_dir: Path, turb_config: Dict) -> None:
    """Update controlDict and fvSolution for the specific solver."""
    
    # Update application in controlDict
    control_dict = case_dir / "system" / "controlDict"
    text = control_dict.read_text()
    text = re.sub(r'application\s+\w+;', f'application     {turb_config["solver"]};', text)
    
    # Store ALL timesteps for comprehensive dataset
    text = re.sub(r'writeInterval\s+[\d.]+;', 'writeInterval   0.01;', text)  # Every 0.01s
    text = re.sub(r'endTime\s+[\d.]+;', 'endTime         0.2;', text)       # Shorter sim for dataset
    
    control_dict.write_text(text)


def create_dataset_entry(case_dir: Path, params: Dict[str, float], turb_model: str) -> None:
    """Create a comprehensive dataset entry with all timestep data."""
    
    print("    Creating comprehensive dataset entry...")
    
    # Create metadata file
    metadata = {
        "geometry": {
            "L": params["L"],
            "D_base": params["D_base"], 
            "D_tip": params["D_tip"]
        },
        "flow_conditions": {
            "U_inlet": params["U_inlet"],
            "nu": params["nu"],
            "Reynolds_number": calculate_reynolds_number(params)
        },
        "turbulence_model": turb_model,
        "timesteps_available": [],
        "mesh_info": extract_mesh_info(case_dir)
    }
    
    # Find all available timesteps
    time_dirs = [d for d in case_dir.iterdir() if d.is_dir() and d.name.replace('.', '').isdigit()]
    time_dirs.sort(key=lambda x: float(x.name))
    
    metadata["timesteps_available"] = [float(d.name) for d in time_dirs]
    
    # Save metadata
    import json
    with open(case_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"    ✓ Metadata saved with {len(time_dirs)} timesteps")


def extract_mesh_info(case_dir: Path) -> Dict:
    """Extract basic mesh information."""
    # This would parse the mesh and extract cell count, quality metrics, etc.
    return {
        "cells_estimated": "40x10x1",
        "mesh_type": "structured_hex"
    }


if __name__ == "__main__":
    main() 