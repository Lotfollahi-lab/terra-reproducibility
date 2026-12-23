#!/usr/bin/env python
"""
Two-host NCCL check for multi-node TERRA training on the tiger GPU cluster.

It starts the process group the way terra/training/main.py does under mpirun
(OMPI_COMM_WORLD_* ranks, init_method tcp://MASTER_ADDR:MASTER_PORT), runs a
barrier, and then times all_reduce of a float32 tensor about the size of
TERRA-96M's gradients (400 MB). Each rank prints its host, the transport
settings, and the PYTHONPATH and TERRA_DATA_DIR it sees: these show whether
variables of the job environment reach the ranks on the second host.
Rank 0 prints 'NCCL PAIR OK' when every all_reduce gave the exact sum.

Launch it as the training script of scripts/train_model_lsf_mpirun_sanger.sh
(TRAINING_SCRIPT_PATH in the job config); the --backend and --fname arguments
that the runner passes are accepted.
"""
import argparse
import datetime
import os
import socket
import sys
import time

import torch
import torch.distributed as dist


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--backend', default='nccl')
    p.add_argument('--fname', default=None)
    p.add_argument('--mbytes', type=int, default=400)
    p.add_argument('--iters', type=int, default=20)
    p.add_argument('--timeout_min', type=int, default=5)
    a, _ = p.parse_known_args(argv)

    local = int(os.environ['OMPI_COMM_WORLD_LOCAL_RANK'])
    world = int(os.environ['OMPI_COMM_WORLD_SIZE'])
    rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
    host = socket.gethostname()
    print(f'rank {rank}/{world} local {local} host {host} '
          f'NCCL_IB_DISABLE={os.environ.get("NCCL_IB_DISABLE")} '
          f'NCCL_IB_HCA={os.environ.get("NCCL_IB_HCA")} '
          f'PYTHONPATH={os.environ.get("PYTHONPATH")} '
          f'TERRA_DATA_DIR={os.environ.get("TERRA_DATA_DIR")} '
          f'torch {torch.__version__} nccl {torch.cuda.nccl.version()} '
          f'gpu {torch.cuda.get_device_name(local)}', flush=True)

    torch.cuda.set_device(local)
    t0 = time.time()
    dist.init_process_group(
        backend=a.backend,
        init_method=f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}",
        rank=rank, world_size=world,
        timeout=datetime.timedelta(minutes=a.timeout_min))
    dist.barrier()
    print(f'rank {rank}: init + barrier {time.time() - t0:.1f} s', flush=True)

    n = a.mbytes * 1024 * 1024 // 4
    expect = float(world * (world + 1) // 2)
    x = torch.full((n,), float(rank + 1), device='cuda')
    dist.all_reduce(x)  # warm-up, also checked
    torch.cuda.synchronize()
    ok = x[0].item() == expect and x[-1].item() == expect
    times = []
    for _ in range(a.iters):
        x.fill_(float(rank + 1))
        torch.cuda.synchronize()
        t = time.time()
        dist.all_reduce(x)
        torch.cuda.synchronize()
        times.append(time.time() - t)
        ok = ok and x[0].item() == expect and x[n // 2].item() == expect \
            and x[-1].item() == expect
    med = sorted(times)[len(times) // 2]
    busbw = 2 * (world - 1) / world * n * 4 / med / 1e9
    print(f'rank {rank}: all_reduce {a.mbytes} MB median {med * 1000:.1f} ms '
          f'(min {min(times) * 1000:.1f}, max {max(times) * 1000:.1f}), '
          f'bus bandwidth {busbw:.2f} GB/s, correct {ok}', flush=True)
    flag = torch.tensor([1 if ok else 0], device='cuda')
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    all_ok = flag.item() == 1
    if rank == 0:
        print('NCCL PAIR OK' if all_ok else 'NCCL PAIR FAIL', flush=True)
    dist.destroy_process_group()
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
