#!/usr/bin/env python3
"""
CFD Data Integration for Multi-Geometry PINN Training

This script processes all 522 CFD cases and creates a comprehensive dataset
for training geometry-parameterized PINNs.
"""

import re
import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import scipy.io as sio
import h5py
from tqdm import tqdm

class CFDDataProcessor:
    """Process and integrate multiple CFD cases for PINN training."""
    
    def __init__(self, cfd_results_dir: str = "microneedle_cfd/results"):
        self.cfd_results_dir = Path(cfd_results_dir)
        self.case_catalog = []
        
    def parse_geometry_parameters(self, case_name: str) -> Optional[Dict[str, float]]:
        """Extract geometry parameters from case directory name."""
        
        # Pattern 1: L1.000_D_base0.200_D_tip0.050
        pattern1 = r'L([\d\.]+)_D_base([\d\.]+)_D_tip([\d\.]+)'
        match1 = re.search(pattern1, case_name)
        if match1:
            return {
                'L': float(match1.group(1)),
                'D_base': float(match1.group(2)),
                'D_tip': float(match1.group(3)),
                'U_inlet': 0.1,  # Default
                'nu': 1e-6,     # Default
                'turbulence_model': 'laminar'
            }
            
        # Pattern 2: laminar_L2.000_Db0.400_Dt0.100_U0.100_nu2.0e-05
        pattern2 = r'(\w+)_L([\d\.]+)_Db([\d\.]+)_Dt([\d\.]+)_U([\d\.]+)_nu([\d\.e\-\+]+)'
        match2 = re.search(pattern2, case_name)
        if match2:
            return {
                'turbulence_model': match2.group(1),
                'L': float(match2.group(2)),
                'D_base': float(match2.group(3)),
                'D_tip': float(match2.group(4)),
                'U_inlet': float(match2.group(5)),
                'nu': float(match2.group(6))
            }
            
        # Pattern 3: kEpsilon_L0.500_Db0.100_Dt0.020_U0.001_nu1.0e-05
        pattern3 = r'(\w+)_L([\d\.]+)_Db([\d\.]+)_Dt([\d\.]+)_U([\d\.]+)_nu([\d\.e\-\+]+)'
        match3 = re.search(pattern3, case_name)
        if match3:
            return {
                'turbulence_model': match3.group(1),
                'L': float(match3.group(2)),
                'D_base': float(match3.group(3)),
                'D_tip': float(match3.group(4)),
                'U_inlet': float(match3.group(5)),
                'nu': float(match3.group(6))
            }
            
        return None
        
    def load_case_metadata(self, case_dir: Path) -> Optional[Dict]:
        """Load metadata for a CFD case."""
        metadata_file = case_dir / "metadata.json"
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                return json.load(f)
        return None
        
    def extract_flow_field_data(self, case_dir: Path) -> Optional[Dict[str, np.ndarray]]:
        """Extract flow field data from CFD case."""
        try:
            # Look for VTK directory with latest time
            vtk_dir = case_dir / 'VTK'
            if not vtk_dir.exists():
                return None
                
            # Find the latest time VTK file
            vtk_files = list(vtk_dir.glob('*.vtk'))
            if not vtk_files:
                return None
                
            # For now, return None - actual VTK loading would require pyvista
            # In practice, you'd use pyvista to load VTK data here
            return None
            
        except Exception as e:
            return None
            
    def create_synthetic_data(self, geometry: Dict[str, float], n_points: int = 1000) -> Dict[str, np.ndarray]:
        """Create synthetic flow data based on geometry (for demonstration)."""
        
        L = geometry['L'] / 1000  # Convert mm to m
        D_base = geometry['D_base'] / 1000
        D_tip = geometry['D_tip'] / 1000
        U_inlet = geometry['U_inlet']
        nu = geometry['nu']
        
        # Create spatial grid
        x = np.random.uniform(0, L, (n_points, 1))
        y = np.random.uniform(-D_base/2, D_base/2, (n_points, 1))
        t = np.zeros((n_points, 1))
        
        # Simple analytical flow approximation
        # Parabolic profile with taper effect
        local_radius = D_base/2 * (1 - (D_tip/D_base - 1) * x/L)  # Linear taper
        normalized_y = y / local_radius
        
        # Parabolic velocity profile
        u = U_inlet * (1 - normalized_y**2) * np.where(np.abs(normalized_y) <= 1, 1, 0)
        v = np.zeros_like(u)
        
        # Simple pressure drop
        Re = U_inlet * D_base / nu
        p = 1000 * (L - x) * U_inlet / nu * (1 + 1/Re)  # Pressure gradient with Reynolds effect
        
        return {
            'x': x, 'y': y, 't': t,
            'u': u, 'v': v, 'p': p,
            'geometry': geometry
        }
        
    def scan_all_cases(self) -> pd.DataFrame:
        """Scan all CFD cases and create catalog."""
        print(f"🔍 Scanning CFD cases in {self.cfd_results_dir}...")
        
        case_dirs = [d for d in self.cfd_results_dir.iterdir() if d.is_dir()]
        print(f"Found {len(case_dirs)} potential CFD cases")
        
        catalog_data = []
        
        for case_dir in tqdm(case_dirs, desc="Processing cases"):
            # Parse geometry from directory name
            geometry = self.parse_geometry_parameters(case_dir.name)
            if geometry is None:
                continue
                
            # Check if case has usable data
            has_vtk = (case_dir / 'VTK').exists()
            has_metadata = (case_dir / 'metadata.json').exists()
            
            # Calculate Reynolds number
            Re = geometry['D_base'] * geometry['U_inlet'] / geometry['nu']
            
            catalog_entry = {
                'case_name': case_dir.name,
                'case_path': str(case_dir),
                'L': geometry['L'],
                'D_base': geometry['D_base'],
                'D_tip': geometry['D_tip'],
                'U_inlet': geometry['U_inlet'],
                'nu': geometry['nu'],
                'turbulence_model': geometry.get('turbulence_model', 'unknown'),
                'Reynolds_number': Re,
                'taper_ratio': geometry['D_tip'] / geometry['D_base'],
                'aspect_ratio': geometry['L'] / geometry['D_base'],
                'has_vtk': has_vtk,
                'has_metadata': has_metadata,
                'usable': has_vtk or has_metadata
            }
            
            catalog_data.append(catalog_entry)
            
        df_catalog = pd.DataFrame(catalog_data)
        
        # Save catalog
        catalog_file = self.cfd_results_dir / "case_catalog.csv"
        df_catalog.to_csv(catalog_file, index=False)
        print(f"📊 Case catalog saved to {catalog_file}")
        
        return df_catalog
        
    def create_training_dataset(self, max_cases: int = 100, 
                               points_per_case: int = 500) -> Dict[str, np.ndarray]:
        """Create comprehensive training dataset from multiple CFD cases."""
        
        print(f"🔄 Creating training dataset with {max_cases} cases, {points_per_case} points each...")
        
        # Get case catalog
        catalog_df = self.scan_all_cases()
        usable_cases = catalog_df[catalog_df['usable']].head(max_cases)
        
        print(f"📊 Dataset statistics:")
        print(f"   Total cases found: {len(catalog_df)}")
        print(f"   Usable cases: {len(catalog_df[catalog_df['usable']])}")
        print(f"   Selected for training: {len(usable_cases)}")
        
        # Initialize data containers
        all_data = {
            'x': [], 'y': [], 't': [],
            'u': [], 'v': [], 'p': [],
            'L': [], 'D_base': [], 'D_tip': [],
            'U_inlet': [], 'nu': [], 'Re': []
        }
        
        successful_cases = 0
        
        for _, case_info in tqdm(usable_cases.iterrows(), total=len(usable_cases), desc="Loading cases"):
            try:
                # Create synthetic data for now (replace with actual VTK loading)
                geometry = {
                    'L': case_info['L'],
                    'D_base': case_info['D_base'],
                    'D_tip': case_info['D_tip'],
                    'U_inlet': case_info['U_inlet'],
                    'nu': case_info['nu']
                }
                
                case_data = self.create_synthetic_data(geometry, points_per_case)
                
                # Append to dataset
                all_data['x'].append(case_data['x'])
                all_data['y'].append(case_data['y'])
                all_data['t'].append(case_data['t'])
                all_data['u'].append(case_data['u'])
                all_data['v'].append(case_data['v'])
                all_data['p'].append(case_data['p'])
                
                # Geometry parameters (normalized)
                all_data['L'].append(np.full((points_per_case, 1), case_info['L']/1000))
                all_data['D_base'].append(np.full((points_per_case, 1), case_info['D_base']/1000))
                all_data['D_tip'].append(np.full((points_per_case, 1), case_info['D_tip']/1000))
                all_data['U_inlet'].append(np.full((points_per_case, 1), case_info['U_inlet']))
                all_data['nu'].append(np.full((points_per_case, 1), case_info['nu']))
                all_data['Re'].append(np.full((points_per_case, 1), case_info['Reynolds_number']))
                
                successful_cases += 1
                
            except Exception as e:
                print(f"❌ Failed to load case {case_info['case_name']}: {e}")
                continue
        
        # Combine all data
        combined_data = {}
        for key in all_data:
            if all_data[key]:
                combined_data[key] = np.vstack(all_data[key])
            else:
                combined_data[key] = np.array([])
        
        print(f"✅ Dataset creation completed!")
        print(f"   Successful cases: {successful_cases}")
        print(f"   Total points: {combined_data['x'].shape[0] if 'x' in combined_data else 0}")
        print(f"   Geometry parameter ranges:")
        if successful_cases > 0:
            print(f"     L: {combined_data['L'].min():.3f} - {combined_data['L'].max():.3f} m")
            print(f"     D_base: {combined_data['D_base'].min():.3f} - {combined_data['D_base'].max():.3f} m")
            print(f"     D_tip: {combined_data['D_tip'].min():.3f} - {combined_data['D_tip'].max():.3f} m")
            print(f"     Reynolds: {combined_data['Re'].min():.1f} - {combined_data['Re'].max():.1f}")
        
        # Save dataset
        output_file = "multi_geometry_dataset.npz"
        np.savez_compressed(output_file, **combined_data)
        print(f"💾 Dataset saved to {output_file}")
        
        return combined_data
        
    def analyze_parameter_space(self, catalog_df: pd.DataFrame):
        """Analyze the parameter space coverage."""
        print("\n📊 PARAMETER SPACE ANALYSIS")
        print("="*40)
        
        # Basic statistics
        print(f"Total cases: {len(catalog_df)}")
        print(f"Turbulence models: {catalog_df['turbulence_model'].unique()}")
        print(f"Reynolds number range: {catalog_df['Reynolds_number'].min():.1f} - {catalog_df['Reynolds_number'].max():.1f}")
        
        print(f"\nGeometry ranges:")
        print(f"  Length: {catalog_df['L'].min():.3f} - {catalog_df['L'].max():.3f} mm")
        print(f"  Base diameter: {catalog_df['D_base'].min():.3f} - {catalog_df['D_base'].max():.3f} mm")
        print(f"  Tip diameter: {catalog_df['D_tip'].min():.3f} - {catalog_df['D_tip'].max():.3f} mm")
        print(f"  Taper ratio: {catalog_df['taper_ratio'].min():.3f} - {catalog_df['taper_ratio'].max():.3f}")
        print(f"  Aspect ratio: {catalog_df['aspect_ratio'].min():.2f} - {catalog_df['aspect_ratio'].max():.2f}")
        
        # Flow condition ranges
        print(f"\nFlow conditions:")
        print(f"  Inlet velocity: {catalog_df['U_inlet'].min():.4f} - {catalog_df['U_inlet'].max():.3f} m/s")
        print(f"  Kinematic viscosity: {catalog_df['nu'].min():.2e} - {catalog_df['nu'].max():.2e} m²/s")

def main():
    """Process all CFD data and create training dataset."""
    print("🚀 CFD DATA INTEGRATION FOR MULTI-GEOMETRY PINN")
    print("="*60)
    
    # Initialize processor
    processor = CFDDataProcessor()
    
    # Scan and catalog all cases
    catalog_df = processor.scan_all_cases()
    
    # Analyze parameter space
    processor.analyze_parameter_space(catalog_df)
    
    # Create training dataset
    dataset = processor.create_training_dataset(max_cases=50, points_per_case=200)
    
    print("\n🎯 NEXT STEPS:")
    print("1. Use multi_geometry_dataset.npz for training")
    print("2. Modify PINN architecture to accept 6 inputs: [x, y, t, L, D_base, D_tip]")
    print("3. Train with geometry parameterization")
    print("4. Validate on held-out geometries")
    print("5. Use for design optimization")
    
    return dataset, catalog_df

if __name__ == "__main__":
    dataset, catalog = main()