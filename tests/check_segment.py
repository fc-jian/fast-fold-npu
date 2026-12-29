"""Check the segmented reduction against the original scatter in a single allocation."""

import os
from pathlib import Path
import sys
import torch
import torch_npu  # noqa: F401

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "engine"), str(root / "third_party/fast-fold-ascend-ops/python")]
from invariants import SegmentMean  # noqa: E402


def run():
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1 and os.environ["FF_NATIVE_LIB"]
    print(torch.npu.get_device_name(0), torch.npu.mem_get_info(), flush=True)
    torch.manual_seed(101)
    count = 0
    for n, b in [(9, 1), (483, 5), (921, 5)]:
        lengths = torch.randint(1, 13, (n,))
        lengths[:5] = torch.tensor([0, 1, 16, 17, 39])
        ids = torch.arange(n).repeat_interleave(lengths)
        for ordered in (True, False):
            idx = (ids if ordered else ids[torch.randperm(len(ids))]).npu()
            for dtype in (torch.bfloat16, torch.float32):
                x = torch.randn((b, len(idx), 768), dtype=dtype, device="npu")
                state = {}
                op = SegmentMean(idx, n, x, state)
                assert state["diffusion_ops"]["reduction"] == "relu_segment"

                def reference():
                    z = x.new_zeros((b, n, 768))
                    z.scatter_add_(1, idx[None, :, None].expand_as(x), x.relu())
                    return z.true_divide_(lengths.clamp_min(1).to(x)[None, :, None])

                torch.testing.assert_close(op(x), reference(), rtol=0, atol=0)
                g = torch.npu.NPUGraph()
                torch.npu.synchronize()
                with torch.npu.graph(g):
                    result = op(x)
                for _ in range(2):
                    x.copy_(torch.randn_like(x))
                    g.replay()
                    torch.testing.assert_close(result, reference(), rtol=0, atol=0)
                print("verified", n, b, ordered, dtype, flush=True)
                torch.npu.synchronize()
                del result, g, op
                torch.npu.empty_cache()
                count += 3
    print("PASS", count, flush=True)


if __name__ == "__main__":
    run()
