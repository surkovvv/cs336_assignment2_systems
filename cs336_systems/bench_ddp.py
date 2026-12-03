import argparse
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from cs336_systems.ddp import NaiveDDP, DDP
from cs336_systems.bench_distributed import setup
from cs336_systems.optimizer_sharding import OptimizerStateSharding
from cs336_basics.transformer import TransformerLM
from cs336_basics.training_utils import AdamW, cross_entropy
from timeit import default_timer as dt
import logging

gpt2_xl_config = {
    "vocab_size": 10000,
    "context_length":  512,
    "num_layers" : 32,
    "d_model" : 2560,
    "num_heads" : 32,
    "d_ff" : 10240,
    "theta" : 10000.0
}

NUM_WARMUP_STEPS = 5
NUM_BENCH_STEPS = 3 # 100
BATCH_SIZE = 4
USE_SYNC = True


def log_memory(place: str, model: DDP, optimizer: torch.optim.Optimizer | None = None):
    model_params_memory = 0
    model_params_grads_memory = 0
    optimizer_memory = 0

    model_device = None
    for param in model.parameters():
        model_params_memory += param.nbytes
        model_device = param.device
        if param.grad is not None:
            model_params_grads_memory += param.grad.nbytes

    if optimizer is not None:
        for _, smth in optimizer.state_dict()["state"].items():
            for _, tnsr in smth.items():
                if torch.is_tensor(tnsr) and tnsr.device == model_device:
                    optimizer_memory += tnsr.nbytes

    print(f"rank = {dist.get_rank()} max memory allocated {place}: ", torch.cuda.max_memory_allocated(model_device))
    print(f"rank = {dist.get_rank()} memory allocated {place}: ", torch.cuda.memory_allocated(model_device))
    print(f"rank = {dist.get_rank()} model params memory allocated {place}: ", model_params_memory)
    print(f"rank = {dist.get_rank()} model params grads memory allocated {place}: ", model_params_grads_memory)
    print(f"rank = {dist.get_rank()} optimizer memory allocated {place}: ", optimizer_memory)



def bench_ddp(rank: int, world_size: int, implementation: str, steps: int, use_sharded_optimizer: bool = False):
    setup(rank, world_size)
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"

    # init
    logging.basicConfig(level=logging.INFO)
    model = TransformerLM(**gpt2_xl_config).to(device)
    ddp_class = {"baseline": NaiveDDP, "overlap": DDP}[implementation]
    ddp_model = ddp_class(model)
    # model initialized, log it
    log_memory("after model init", ddp_model)
    if use_sharded_optimizer:
        optimizer = OptimizerStateSharding(
            ddp_model.parameters(),
            AdamW,
            lr=0.1,
            weight_decay=0.05,
            betas=(0.9, 0.95),
            eps=1e-6,
        )
    else:
        optimizer = AdamW(ddp_model.parameters(), lr=0.1, betas=(0.9, 0.95), eps=1e-6, weight_decay=0.05)

    assert BATCH_SIZE % world_size == 0, 'BATCH SIZE SHOULD BE DEVIDED BY WORLD SIZE'
    mini_batch_size = BATCH_SIZE // world_size

    # warmup
    for w_step in range(NUM_WARMUP_STEPS):
        input_data = torch.randint(0, gpt2_xl_config['vocab_size'], (mini_batch_size, gpt2_xl_config['context_length']), device=device)
        optimizer.zero_grad()
        logits = ddp_model(input_data)
        loss = cross_entropy(logits, input_data)  # same size, for bench it's ok
        loss.backward()
        ddp_model.finish_gradient_synchronization()
        # before optimizer step, log memory
        log_memory(f"before optimizer step inside warmup #{w_step}", ddp_model, optimizer.optimizer if use_sharded_optimizer else optimizer)
        optimizer.step()

        # directly after optimizer step, log memory
        log_memory(f"after optimizer step inside warmup #{w_step}", ddp_model, optimizer.optimizer if use_sharded_optimizer else optimizer)

    if torch.cuda.is_available():
        dist.barrier(device_ids=[rank])
        torch.cuda.synchronize(device)

    e2e_times = []
    communication_times = []

    for step in range(steps):
        # input_data = torch.randint(0, gpt2_xl_config['vocab_size'], (mini_batch_size, gpt2_xl_config['context_length']), device=device)
        start_time = dt()
        optimizer.zero_grad()
        logits = ddp_model(input_data)
        loss = cross_entropy(logits, input_data)  # same size, for bench it's ok(2)
        backward_range = torch.cuda.nvtx.range(f"rank {rank} / backward") if device != "cpu" else nullcontext()
        with backward_range:
            loss.backward()

        if USE_SYNC and torch.cuda.is_available():
            torch.cuda.synchronize(device)

        time_before_communication = dt()
        ddp_model.finish_gradient_synchronization()

        if USE_SYNC and torch.cuda.is_available():
            torch.cuda.synchronize(device)
        
        time_after_communication = dt()
        log_memory(f"before optimizer step inside step #{step}", ddp_model, optimizer.optimizer if use_sharded_optimizer else optimizer)
        optimizer.step()
        log_memory(f"after optimizer step inside step #{step}", ddp_model, optimizer.optimizer if use_sharded_optimizer else optimizer)

        if torch.cuda.is_available():
            torch.cuda.synchronize(device)

        end_time = dt()

        e2e_times.append((end_time - start_time) * 1000)  # ms
        communication_times.append((time_after_communication - time_before_communication) * 1000)

    e2e_times_tensor = torch.tensor(e2e_times, device=device)
    communication_times_tesnor = torch.tensor(communication_times, device=device)
    proportion_tensor = communication_times_tesnor / e2e_times_tensor

    dist.all_reduce(e2e_times_tensor, op=dist.ReduceOp.MAX)
    dist.all_reduce(communication_times_tesnor, op=dist.ReduceOp.MAX)
    dist.all_reduce(proportion_tensor, op=dist.ReduceOp.AVG)

    if rank == 0:
        print("E2E times(max among ranks): ", e2e_times_tensor)
        print("Communication times(max among ranks): ", communication_times_tesnor)
        print("Proportion (avg among ranks): ", proportion_tensor)

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--implementation", choices=("baseline", "overlap"), default="overlap")
    parser.add_argument("--steps", type=int, default=NUM_BENCH_STEPS)
    parser.add_argument("--use_optimizer_sharding", action="store_true", default=False)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")

    world_size = 2
    mp.spawn(bench_ddp, args=(world_size, args.implementation, args.steps, args.use_optimizer_sharding), nprocs=world_size)
