# Optimizer state sharding memory accounting

On one node with two GPUs and the XL model, both runs had a cumulative peak of **12.82 GiB per GPU** after model initialization and **26.77 GiB** just before the first warmup `optimizer.step()`. Just after that step, the peak reached **51.29 GiB** without sharding and **77.15 GiB** with sharding on rank 0, while the weights and gradients each occupied **12.69 GiB per GPU** and the two AdamW moments shrank from **25.38 GiB per GPU** to **12.88 GiB** on rank 0 and **12.50 GiB** on rank 1. Sharding reduced rank 0's current allocation from **51.00 to 38.50 GiB** at that checkpoint, and the higher peak is consistent with temporary buffers created to gather updated model parameters during the optimizer step.

## Current and peak memory

![Current and cumulative peak allocated GPU memory at each checkpoint for both ranks](pictures/optimizer-state-sharding/memory-over-time.png)

*Figure 1. Current allocation and cumulative peak before and after each optimizer step. The unsharded run eventually peaked at 52.15 GiB per GPU.*

## Memory breakdown

![Model weights, gradients, and AdamW state memory at each checkpoint for both ranks](pictures/optimizer-state-sharding/memory-breakdown.png)

*Figure 2. Memory occupied by model weights, gradients, and AdamW states. The weights and gradients occupy equal amounts of memory at the checkpoints after the first backward pass.*

## Training speed

On one node with two GPUs and the XL model, I averaged the slowest rank's end-to-end time over three post-warmup iterations. Mean iteration time fell from **711.41 ms** without optimizer state sharding to **698.49 ms** with sharding, a **1.82% decrease** in this pair of runs. The result is consistent with the time saved by updating only a local parameter shard outweighing the cost of gathering the updated parameters, with both effects included in the end-to-end timing.
