# On-Policy Delta Distillation
# Copyright (c) 2026-present NAVER Corp.
# Apache-2.0

"""Distributed helpers shared across the OPD/OPDPO/ExOPD trainers."""
from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist

# Module-level singletons so the gloo group is created once and the monkeypatch is
# applied at most once per process.
_GLOO_PG = None
_PATCHED = False


def _ensure_gloo_socket_ifname() -> None:
    """Best-effort: pin GLOO_SOCKET_IFNAME to the NIC that routes to MASTER_ADDR.

    In the multi-node vLLM-server jobs NCCL runs over InfiniBand (NCCL_IB_HCA) and no
    socket interface is set. gloo cannot use IB — it needs a TCP/ethernet NIC, and in a
    multi-NIC container its auto-detection can pick the wrong one (docker0 / lo) and hang.
    We resolve the interface whose local IP is the source address used to reach MASTER_ADDR
    (the c10d rendezvous host, proven reachable) and pin gloo to it. Fully guarded: any
    failure leaves GLOO_SOCKET_IFNAME unset so gloo falls back to its own auto-detection
    (no worse than before). Respects an already-set GLOO_SOCKET_IFNAME.
    """
    if os.environ.get("GLOO_SOCKET_IFNAME"):
        return
    master = os.environ.get("MASTER_ADDR") or os.environ.get("TRAIN_MASTER_HOST")
    if not master:
        return
    try:
        ip = socket.gethostbyname(master)
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((ip, 80))          # no packets sent; just resolves the route
            src_ip = s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return
    try:
        import fcntl
        import struct
        for _idx, name in socket.if_nameindex():
            try:
                sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                try:
                    addr = socket.inet_ntoa(
                        fcntl.ioctl(
                            sk.fileno(),
                            0x8915,  # SIOCGIFADDR
                            struct.pack("256s", name[:15].encode()),
                        )[20:24]
                    )
                finally:
                    sk.close()
            except Exception:
                continue
            if addr == src_ip:
                os.environ["GLOO_SOCKET_IFNAME"] = name
                return
    except Exception:
        return


def install_gloo_object_broadcast(is_main: bool = False) -> None:
    """Route trl's vLLM-server `broadcast_object_list` over a gloo (CPU/TCP) process
    group instead of the default NCCL (GPU) group.

    Why: in the 4-node vLLM-server setup the generation payload (prompt/completion ids
    + logprobs) is distributed from rank 0 to all training ranks via
    `accelerate.utils.broadcast_object_list`, which uses NCCL. On a faulty NCCL transport
    this corrupts the byte buffer differently on each rank (observed: `UnicodeDecodeError`
    / `UnpicklingError` with varying bad bytes such as 0x94 / 0x9c), killing the run.
    gloo broadcasts over TCP on CPU (checksummed), bypassing the NCCL/GPU path entirely.
    The payload is small (tens of MB, once per generation step) so the CPU broadcast is
    negligible against the multi-minute step time.

    Idempotent and safe to call from every trainer `__init__`. MUST be called collectively
    by all training ranks (it creates a gloo process group via a collective `new_group`).
    No-op if torch.distributed is not initialized (single-process runs).
    """
    global _GLOO_PG, _PATCHED
    if _PATCHED:
        return
    if not (dist.is_available() and dist.is_initialized()):
        return

    # Collective: every rank of the default group joins the gloo group (all ranks).
    if _GLOO_PG is None:
        _ensure_gloo_socket_ifname()
        _GLOO_PG = dist.new_group(backend="gloo")

    try:
        import trl.generation.vllm_generation as _vg
    except Exception:
        return

    def _gloo_broadcast_object_list(object_list, from_process: int = 0, **_kwargs):
        # Mirrors accelerate.utils.broadcast_object_list's signature (object_list,
        # from_process); forces the gloo group + CPU device so the transfer avoids NCCL.
        dist.broadcast_object_list(
            object_list, src=from_process, group=_GLOO_PG, device=torch.device("cpu")
        )

    _vg.broadcast_object_list = _gloo_broadcast_object_list
    _PATCHED = True
    if is_main:
        print(
            "  [gloo_bcast] trl vLLM-server broadcast_object_list routed over gloo (CPU) "
            "to bypass NCCL transport corruption",
            flush=True,
        )
