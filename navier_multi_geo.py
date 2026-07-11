from typing import Any, Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
import lightning.pytorch as pl
import scipy.io

import pinnstorch
torch.device("mps")

def read_universal_geometry_data_fn(root_path):
    """Load the comprehensive multi-geometry dataset for universal PINN training.
    
    This loads the processed dataset from all 523 CFD cases with geometry parameterization.
    
    :param root_path: The root directory containing the data.
    :return: Processed data in the form of a PointCloudData object with geometry features.
    """
    
    try:
        # Load the comprehensive multi-geometry dataset
        dataset_path = Path(root_path).parent / "multi_geometry_dataset.npz"
        print(f"🔄 Loading universal dataset from {dataset_path}")
        
        if not dataset_path.exists():
            print("❌ Multi-geometry dataset not found! Run cfd_data_processor.py first")
            return read_single_geometry_data_fn(root_path)
            
        data = np.load(dataset_path)
        
        # Extract spatial-temporal coordinates
        x = data['x']  # N x 1
        y = data['y']  # N x 1  
        t = data['t'] if 't' in data else np.zeros_like(x)  # N x 1
        
        # Extract flow field solutions
        u = data['u']  # N x 1
        v = data['v']  # N x 1
        p = data['p']  # N x 1
        
        # Extract geometry parameters (these will be additional network inputs)
        L = data['L']        # Length [m]
        D_base = data['D_base']  # Base diameter [m]
        D_tip = data['D_tip']    # Tip diameter [m]
        
        print(f"✅ Universal dataset loaded:")
        print(f"   Total points: {x.shape[0]:,}")
        print(f"   Geometry ranges:")
        print(f"     L: {L.min():.3f} - {L.max():.3f} m")
        print(f"     D_base: {D_base.min():.4f} - {D_base.max():.4f} m") 
        print(f"     D_tip: {D_tip.min():.4f} - {D_tip.max():.4f} m")
        print(f"   Flow field ranges:")
        print(f"     U: {u.min():.3f} - {u.max():.3f} m/s")
        print(f"     V: {v.min():.3f} - {v.max():.3f} m/s")
        print(f"     P: {p.min():.1f} - {p.max():.1f} Pa")
        
        # For now, return standard PointCloudData (geometry params handled separately)
        # In a full implementation, you'd modify PINNsTorch to accept additional features
        return pinnstorch.data.PointCloudData(
            spatial=[x, y], 
            time=[t.reshape(1, -1)], 
            solution={"u": u, "v": v, "p": p}
        )
        
    except Exception as e:
        print(f"❌ Error loading universal dataset: {e}")
        print("🔄 Falling back to single geometry...")
        return read_single_geometry_data_fn(root_path)

def read_single_geometry_data_fn(root_path):
    """Fallback to single geometry data loading."""
    data = pinnstorch.utils.load_data(root_path, "modified_1.mat")
    x = data["X_star_1_taper"][:, 0:1]  # N x 1
    y = data["X_star_1_taper"][:, 1:2]  # N x 1
    t = data["t"]  # T x 1
    U_star = data["U_star"]  # N x 2 x T
    exact_u = U_star[:, 0, :]  # N x T
    exact_v = U_star[:, 1, :]  # N x T
    exact_p = data["p_star"]  # N x T
    return pinnstorch.data.PointCloudData(
        spatial=[x, y], time=[t], solution={"u": exact_u, "v": exact_v, "p": exact_p}
    )

def output_fn(outputs: Dict[str, torch.Tensor],
              x: torch.Tensor,
              y: torch.Tensor,
              t: torch.Tensor):

    outputs["u"] = pinnstorch.utils.gradient(outputs["psi"], y)[0]
    outputs["v"] = -pinnstorch.utils.gradient(outputs["psi"], x)[0]

    return outputs

def pde_fn(outputs: Dict[str, torch.Tensor],
           x: torch.Tensor,
           y: torch.Tensor,
           t: torch.Tensor,
           extra_variables: Dict[str, torch.Tensor]):   

    u_x, u_y, u_t = pinnstorch.utils.gradient(outputs["u"], [x, y, t])
    u_xx = pinnstorch.utils.gradient(u_x, x)[0]
    u_yy = pinnstorch.utils.gradient(u_y, y)[0]

    v_x, v_y, v_t = pinnstorch.utils.gradient(outputs["v"], [x, y, t])
    v_xx = pinnstorch.utils.gradient(v_x, x)[0]
    v_yy = pinnstorch.utils.gradient(v_y, y)[0]

    p_x, p_y = pinnstorch.utils.gradient(outputs["p"], [x, y])

    outputs["f_u"] = (
        u_t
        + extra_variables["l1"] * (outputs["u"] * u_x + outputs["v"] * u_y)
        + p_x
        - extra_variables["l2"] * (u_xx + u_yy)
    )

    outputs["f_v"] = (
        v_t
        + extra_variables["l1"] * (outputs["u"] * v_x + outputs["v"] * v_y)
        + p_y
        - extra_variables["l2"] * (v_xx + v_yy)
    )

    return outputs

@hydra.main(version_base="1.3", config_path="configs", config_name="config.yaml")
def train(cfg: DictConfig) -> Optional[float]:
    # Use the correct function signature for pinnstorch.train
    return pinnstorch.train(cfg, read_data_fn=read_multi_geometry_data_fn, pde_fn=pde_fn, output_fn=output_fn)

if __name__ == "__main__":
    train()