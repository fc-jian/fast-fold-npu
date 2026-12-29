"""Device-task capture after warm-up. Keep raw profiler files outside release builds."""

import ctypes as c
from pathlib import Path
import torch
import time


def timed_window(net, output, record):
    ptr = c.c_void_p
    prof = c.CDLL("libmsprofiler.so")
    if not hasattr(prof, "aclprofInit"):
        prof = c.CDLL("libascendcl.so")
    prof.aclprofInit.argtypes = [c.c_char_p, c.c_size_t]
    prof.aclprofCreateConfig.argtypes = [
        c.POINTER(c.c_uint32),
        c.c_uint32,
        c.c_int,
        ptr,
        c.c_uint64,
    ]
    prof.aclprofCreateConfig.restype = ptr
    for f in (prof.aclprofStart, prof.aclprofStop, prof.aclprofDestroyConfig):
        f.argtypes = [ptr]

    def check(rc):
        if rc != 0:
            raise RuntimeError("CANN profile status " + str(rc))

    cfg = None
    count = 0
    t0 = 0

    def after(m, args, out):
        nonlocal cfg, count, t0
        count += 1
        if count == 5:
            torch.npu.synchronize()
            folder = Path(output) / "capture"
            folder.mkdir()
            path = str(folder).encode()
            check(prof.aclprofInit(path, len(path)))
            dev = c.c_uint32(torch.npu.current_device())
            cfg = prof.aclprofCreateConfig(c.byref(dev), 1, 255, None, 3)
            if not cfg:
                raise RuntimeError("aclprofCreateConfig")
            check(prof.aclprofStart(cfg))
            t0 = time.monotonic()
        if count == 9:
            torch.npu.synchronize()
            dt = time.monotonic() - t0
            check(prof.aclprofStop(cfg))
            check(prof.aclprofDestroyConfig(cfg))
            check(prof.aclprofFinalize())
            record["profile_steps"] = [6, 7, 8, 9]
            print("Device timing recorded", dt, flush=True)

    net.register_forward_hook(after)
