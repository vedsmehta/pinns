#!/usr/bin/env python3
"""
analyze_dataset.py

Tools for analyzing and processing the comprehensive microneedle CFD dataset.
This script helps you load, visualize, and prepare data for PINN training.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns

def load_dataset_catalog(results_dir: Path) -> pd.DataFrame:
    """Load metadata from all simulation cases into a pandas DataFrame."""
    
    catalog_data = []
    
    for case_dir in results_dir.iterdir():
        if not case_dir.is_dir():
            continue
            
        metadata_file = case_dir / "metadata.json"
        if not metadata_file.exists():
            continue
            
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Flatten metadata for DataFrame
        row = {
            'case_name': case_dir.name,
            'case_path': str(case_dir),
            'L': metadata['geometry']['L'],
            'D_base': metadata['geometry']['D_base'],
            'D_tip': metadata['geometry']['D_tip'],
            'U_inlet': metadata['flow_conditions']['U_inlet'],
            'nu': metadata['flow_conditions']['nu'],
            'Re': metadata['flow_conditions']['Reynolds_number'],
            'turbulence_model': metadata['turbulence_model'],
            'num_timesteps': len(metadata['timesteps_available']),
            'max_time': max(metadata['timesteps_available']) if metadata['timesteps_available'] else 0
        }
        catalog_data.append(row)
    
    return pd.DataFrame(catalog_data)


def analyze_parameter_space(df: pd.DataFrame) -> None:
    """Analyze and visualize the parameter space coverage."""
    
    print("=== DATASET PARAMETER SPACE ANALYSIS ===")
    print(f"Total cases: {len(df)}")
    print(f"Turbulence models: {df['turbulence_model'].unique()}")
    print(f"Reynolds number range: {df['Re'].min():.1f} - {df['Re'].max():.1f}")
    print(f"Geometry ranges:")
    print(f"  Length: {df['L'].min():.3f} - {df['L'].max():.3f} mm")
    print(f"  Base diameter: {df['D_base'].min():.3f} - {df['D_base'].max():.3f} mm")
    print(f"  Tip diameter: {df['D_tip'].min():.3f} - {df['D_tip'].max():.3f} mm")
    
    # Create parameter space visualizations
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Reynolds number distribution
    axes[0,0].hist(df['Re'], bins=20, alpha=0.7)
    axes[0,0].set_xlabel('Reynolds Number')
    axes[0,0].set_ylabel('Count')
    axes[0,0].set_title('Reynolds Number Distribution')
    
    # Geometry space
    scatter = axes[0,1].scatter(df['L'], df['D_base'], c=df['D_tip'], cmap='viridis')
    axes[0,1].set_xlabel('Length (mm)')
    axes[0,1].set_ylabel('Base Diameter (mm)')
    axes[0,1].set_title('Geometry Parameter Space')
    plt.colorbar(scatter, ax=axes[0,1], label='Tip Diameter (mm)')
    
    # Taper ratio analysis
    df['taper_ratio'] = df['D_tip'] / df['D_base']
    axes[0,2].scatter(df['L'], df['taper_ratio'], c=df['Re'], cmap='plasma')
    axes[0,2].set_xlabel('Length (mm)')
    axes[0,2].set_ylabel('Taper Ratio (D_tip/D_base)')
    axes[0,2].set_title('Taper Ratio vs Length')
    
    # Turbulence model distribution
    turb_counts = df['turbulence_model'].value_counts()
    axes[1,0].pie(turb_counts.values, labels=turb_counts.index, autopct='%1.1f%%')
    axes[1,0].set_title('Turbulence Model Distribution')
    
    # Flow velocity vs Reynolds number
    axes[1,1].scatter(df['U_inlet'], df['Re'], c=df['nu'], cmap='coolwarm')
    axes[1,1].set_xlabel('Inlet Velocity (m/s)')
    axes[1,1].set_ylabel('Reynolds Number')
    axes[1,1].set_title('Flow Conditions')
    axes[1,1].set_xscale('log')
    
    # Timestep coverage
    axes[1,2].scatter(df['Re'], df['num_timesteps'], alpha=0.6)
    axes[1,2].set_xlabel('Reynolds Number')
    axes[1,2].set_ylabel('Number of Timesteps')
    axes[1,2].set_title('Temporal Resolution Coverage')
    
    plt.tight_layout()
    plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()


def load_case_timeseries(case_dir: Path, field: str = 'U') -> Dict:
    """Load time series data for a specific case and field."""
    
    vtk_dir = case_dir / "VTK"
    if not vtk_dir.exists():
        raise FileNotFoundError(f"VTK directory not found in {case_dir}")
    
    # For now, return placeholder - actual implementation would use meshio or pyvista
    # to load each timestep's VTK files
    
    return {
        'timesteps': [],
        'field_data': [],
        'coordinates': [],
        'metadata': {}
    }


def create_pinn_training_data(results_dir: Path, output_dir: Path) -> None:
    """Create training data files suitable for PINN training."""
    
    output_dir.mkdir(exist_ok=True)
    df = load_dataset_catalog(results_dir)
    
    print("=== CREATING PINN TRAINING DATASET ===")
    
    # Group by turbulence model for separate training sets
    for turb_model in df['turbulence_model'].unique():
        model_df = df[df['turbulence_model'] == turb_model]
        
        print(f"Processing {turb_model} cases: {len(model_df)} simulations")
        
        # Create training data structure
        training_data = {
            'metadata': {
                'turbulence_model': turb_model,
                'num_cases': len(model_df),
                'parameter_ranges': {
                    'L': [model_df['L'].min(), model_df['L'].max()],
                    'D_base': [model_df['D_base'].min(), model_df['D_base'].max()],
                    'D_tip': [model_df['D_tip'].min(), model_df['D_tip'].max()],
                    'U_inlet': [model_df['U_inlet'].min(), model_df['U_inlet'].max()],
                    'nu': [model_df['nu'].min(), model_df['nu'].max()],
                    'Re': [model_df['Re'].min(), model_df['Re'].max()]
                }
            },
            'cases': []
        }
        
        # Process each case (placeholder for actual data loading)
        for _, case_row in model_df.iterrows():
            case_data = {
                'case_name': case_row['case_name'],
                'parameters': {
                    'L': case_row['L'],
                    'D_base': case_row['D_base'],
                    'D_tip': case_row['D_tip'],
                    'U_inlet': case_row['U_inlet'],
                    'nu': case_row['nu'],
                    'Re': case_row['Re']
                },
                'data_file': f"{case_row['case_name']}_data.npz"  # Will contain X, U, p, t arrays
            }
            training_data['cases'].append(case_data)
        
        # Save training metadata
        with open(output_dir / f"{turb_model}_training_metadata.json", 'w') as f:
            json.dump(training_data, f, indent=2)
    
    print(f"✓ Training data metadata saved to {output_dir}")


def main():
    """Main analysis function."""
    
    results_dir = Path(__file__).parent / "results"
    
    if not results_dir.exists():
        print("No results directory found. Run the parameter sweep first.")
        return
    
    # Load and analyze dataset
    df = load_dataset_catalog(results_dir)
    
    if df.empty:
        print("No simulation data found in results directory.")
        return
    
    # Analyze parameter space
    analyze_parameter_space(df)
    
    # Create PINN training data
    training_dir = Path(__file__).parent / "training_data"
    create_pinn_training_data(results_dir, training_dir)
    
    # Save dataset catalog
    df.to_csv("dataset_catalog.csv", index=False)
    print(f"✓ Dataset catalog saved with {len(df)} cases")


if __name__ == "__main__":
    main() 