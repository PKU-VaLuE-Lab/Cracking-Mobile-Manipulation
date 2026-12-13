#!/usr/bin/env python3
"""NCCL topology/all-reduce check. Run with torchrun once on each node."""
import argparse
from datetime import timedelta
import json
import os
import socket


def main():
    import torch
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-min", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=3)
    args = parser.parse_args()
    if args.timeout_min <= 0 or args.iterations <= 0:
        parser.error("timeout and iterations must be positive")
    local_rank = int(os.environ["LOCAL_RANK"])
    if not torch.cuda.is_available() or local_rank >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {local_rank} unavailable")
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=args.timeout_min))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        topology = dict(rank=rank, local_rank=local_rank, world_size=world, host=socket.gethostname(),
                        device=torch.cuda.get_device_name(local_rank),
                        master_addr=os.environ.get("MASTER_ADDR"),
                        nccl_socket=os.environ.get("NCCL_SOCKET_IFNAME"),
                        gloo_socket=os.environ.get("GLOO_SOCKET_IFNAME"),
                        ib_hca=os.environ.get("NCCL_IB_HCA"), gid_index=os.environ.get("NCCL_IB_GID_INDEX"))
        print(json.dumps(topology), flush=True)
        expected = world * (world + 1) / 2
        for _ in range(args.iterations):
            tensor = torch.full((1024 * 1024,), float(rank + 1), device="cuda", dtype=torch.float32)
            dist.all_reduce(tensor)
            torch.cuda.synchronize()
            if not torch.all(tensor == expected).item():
                raise RuntimeError(f"All-reduce failed on rank {rank}")
        dist.barrier()
        if rank == 0:
            print(json.dumps(dict(result="PASS", ranks=world, iterations=args.iterations)), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
