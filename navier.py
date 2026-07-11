from typing import Any, Dict, List, Optional, Tuple

import hydra
import numpy as np
import torch
from omegaconf import DictConfig
import lightning.pytorch as pl

import pinnstorch
torch.device("mps")
def read_data_fn(root_path):
    """Read and preprocess data from the specified root path.

    :param root_path: The root directory containing the data.
    :return: Processed data in the form of a PointCloudData object.
    """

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

# mesh = pinnstorch.data.PointCloud(root_dir='./data',
#                                   read_data_fn=read_data_fn)
# N_f = 5000 # number of sample points (balances computational efficiency and density)
# me_s = pinnstorch.data.MeshSampler(mesh=mesh, num_sample=N_f, solution=['u', 'v'], collection_points= ['f_v', 'f_u'])
# # mesh parameter defines spatial-temporal domain
# # collection points - targets for collection points
# val_s = pinnstorch.data.MeshSampler(mesh=mesh, solution = ['u', 'v', 'p'])
# pred_s = pinnstorch.data.MeshSampler(mesh=mesh, solution = ['u' ,'v', 'p'], idx_t=100)
# # define neural networks
# net = pinnstorch.models.FCN(layers=[3, 20, 20, 20, 20, 20, 20, 20, 20, 2],
#                             output_names = ['psi', 'p'], lb=mesh.lb, ub=mesh.ub)
# # modules
# train_datasets = [me_s]
# val_dataset = val_s
# pred_dataset = pred_s

# datamodule = pinnstorch.data.PINNDataModule(train_datasets = train_datasets,
#                                             val_dataset = val_dataset,
#                                             pred_dataset = pred_dataset)

# # used to define training, validation, prediciont, and test datasets
# # pinn module
# model = pinnstorch.models.PINNModule(net = net,
#                                      pde_fn = pde_fn,
#                                      output_fn = output_fn,
#                                      extra_variables={"l1":0.0, "l2": 0.0})
# # net: neural network
# # pde_fn: pde function
# # output_fn: output function to process output
# # loss_fn: loss function to use (default is sse)
# trainer = pl.Trainer(accelerator="gpu", devices=1)

@hydra.main(version_base="1.3", config_path="configs", config_name="config.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    :param cfg: DictConfig configuration composed by Hydra.
    :return: Optional[float] with optimized metric value.
    """

    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    pinnstorch.utils.extras(cfg)

    # train the model
    metric_dict, _ = pinnstorch.train(
        cfg, read_data_fn=read_data_fn, pde_fn=pde_fn, output_fn=output_fn
    )

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = pinnstorch.utils.get_metric_value(
        metric_dict=metric_dict, metric_names=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()



# trainer.fit(model=model, datamodule=datamodule)
# trainer.validate(model=model, datamodule=datamodule, )

# preds_list = trainer.predict(model=model, datamodule=datamodule)
# preds_dict = pinnstorch.utils.fix_predictions(preds_list)
# pinnstorch.utils.navier_stokes(mesh=mesh,
#                                   preds=preds_dict,
#                                   train_datasets=train_datasets,
#                                   val_dataset=val_dataset,
#                                   file_name='out')