import torch
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Type, Any
import torch.distributed as dist
from collections import defaultdict
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors


class OptimizerStateSharding(Optimizer):
    def __init__(self, params, optimizer_cls: Type[Optimizer], **kwargs):
        self.tensors_counter = 0
        self.param_rank_mapping = {}
        self.rank_params_mapping = defaultdict(list)
        self.rank_groups_mapping = defaultdict(list)
        self.optimizer = None
        super().__init__(params, kwargs)
        current_rank = dist.get_rank()
        self.optimizer = optimizer_cls(self.rank_groups_mapping[current_rank], **kwargs)

    def step(self, closure = None, **kwargs):
        self.optimizer.step(closure, **kwargs)

        current_rank = dist.get_rank()
        updated_params_for_current_rank = self.rank_params_mapping[current_rank]

        # make output tensor_list
        max_size_among_ranks = 0
        self.actual_sizes_for_ranks = {}

        for rank in self.rank_params_mapping:
            current_rank_total_size = 0
            for param in self.rank_params_mapping[rank]:
                current_rank_total_size += param.numel()
                self.actual_sizes_for_ranks[rank] = current_rank_total_size

            # print(f"rank {rank} total size is: {current_rank_total_size}")
            max_size_among_ranks = max(max_size_among_ranks, current_rank_total_size)
        
        # flat
        flat_updated_params = _flatten_dense_tensors(updated_params_for_current_rank)
        missing_elements = max_size_among_ranks - flat_updated_params.numel()
        flat_updated_params_padded = F.pad(flat_updated_params, (0, missing_elements), mode='constant', value=0)
        output_tensor_list = [
            torch.zeros(max_size_among_ranks, dtype=flat_updated_params.dtype, device=flat_updated_params.device) 
            for _ in range(dist.get_world_size())
        ]
        
        dist.all_gather(output_tensor_list, flat_updated_params_padded)
        # unflat + update
        for rank in self.rank_params_mapping:
            useful_params = output_tensor_list[rank][:self.actual_sizes_for_ranks[rank]]
            unflatten_updated_params = _unflatten_dense_tensors(useful_params, self.rank_params_mapping[rank])

            for updated_param, orig_param in zip(unflatten_updated_params, self.rank_params_mapping[rank]):
                with torch.no_grad():
                    orig_param.copy_(updated_param)

    def add_param_group(self, param_group: dict[str, Any]):
        super().add_param_group(param_group)
        
        world_size = dist.get_world_size()
        kwargs = {k: v for k, v in param_group.items() if k != "params"}
        params_for_rank = defaultdict(list)
        for param in param_group.get("params", []):
            rank_of_param = self.tensors_counter % world_size

            self.param_rank_mapping[param] = rank_of_param
            self.rank_params_mapping[rank_of_param].append(param)
            params_for_rank[rank_of_param].append(param)

            self.tensors_counter += 1

        current_rank = dist.get_rank()
        local_param_group = {"params": params_for_rank[current_rank], **kwargs}

        if self.optimizer is not None:
            self.optimizer.add_param_group(local_param_group)
        else:
            self.rank_groups_mapping[current_rank].append(local_param_group)
