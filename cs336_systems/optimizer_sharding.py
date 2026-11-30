import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Type, Any
import torch.distributed as dist
from collections import defaultdict


class OptimizerStateSharding(Optimizer):
    def __init__(self, params, optimizer_cls: Type[Optimizer], **kwargs):
        self.tensors_counter = 0
        self.param_rank_mapping = {}
        self.rank_groups_mapping = defaultdict(list)
        self.optimizer = None
        super().__init__(self, params, **kwargs)
        current_rank = dist.get_rank()
        self.optimizer = optimizer_cls(self.rank_groups_mapping[current_rank], **kwargs)

    def step(self, closure, **kwargs):
        self.optimizer.step(closure, **kwargs)
        dist.all_gather()

    def add_param_group(self, param_group: dict[str, Any]):
        world_size = dist.get_world_size()
        kwargs = {k: v for k, v in param_group.items() if k != "params"}
        params_for_rank = defaultdict(list)
        for param in param_group.get("params", []):
            rank_of_param = self.tensors_counter % world_size
            self.param_rank_mapping[param] = rank_of_param
            self.tensors_counter += 1
            params_for_rank[rank_of_param].append(param)

        current_rank = dist.get_rank()
        local_param_group = {"params": params_for_rank[current_rank], **kwargs}

        if self.optimizer is not None:
            self.optimizer.add_param_group(local_param_group)
        else:
            self.rank_groups_mapping[current_rank].append(local_param_group)
