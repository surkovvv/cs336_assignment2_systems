import torch
import torch.nn as nn
import torch.distributed as dist
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from functools import partial
import logging

logger = logging.getLogger(__name__)


class NaiveDDP(nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module

        for _, param in self.module.named_parameters():
            with torch.no_grad():
                dist.broadcast(param, src=0)

    def forward(self, *inputs, **kwargs) -> torch.Tensor:
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        gradients_to_communicate = []
        for _, param in self.module.named_parameters():
            if param.requires_grad and param.grad is not None:
                gradients_to_communicate.append(param.grad)
                # dist.all_reduce(param.grad, op=dist.ReduceOp.AVG)

        flatten_grad_tensors = _flatten_dense_tensors(gradients_to_communicate)
        
        dist.all_reduce(flatten_grad_tensors, op=dist.ReduceOp.AVG)
        
        unflatten_reduced_gradients = _unflatten_dense_tensors(flatten_grad_tensors, gradients_to_communicate)

        for orig_grad, reduced_grad in zip(gradients_to_communicate, unflatten_reduced_gradients):
            orig_grad.copy_(reduced_grad)


class DDP(NaiveDDP):
    def __init__(self, module: torch.nn.Module):
        super().__init__(module)
        self.hanldes = []
        for param_name, param in self.module.named_parameters():
            if param.requires_grad:
                named_hook = partial(self.all_reduce_hook, param_name=param_name)
                param.register_post_accumulate_grad_hook(named_hook)

    def all_reduce_hook(self, param: nn.Parameter, param_name: str,):
        self.hanldes.append(dist.all_reduce(param.grad, op=dist.ReduceOp.AVG, async_op=True))
        logger.debug("rank:%s queued post_grad_hook for %s", dist.get_rank(), param_name)

    def finish_gradient_synchronization(self):
        for handle in self.hanldes:
            handle.wait()
        self.hanldes.clear()
