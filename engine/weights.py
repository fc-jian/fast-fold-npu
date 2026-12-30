"""Strict checkpoint loading with aligned chunks of the original state dict."""

import os
import time
import torch


def grouped_transfer(state, expected, device, stats, verify=False):
    """Bounded staging in host RAM avoids a separate mapped-file DMA per tensor."""
    groups = {}
    for key, v in state.items():
        if tuple(v.shape) != tuple(expected[key].shape) or v.device.type != "cpu":
            raise ValueError(f"Unexpected weight metadata at {key}")
        groups.setdefault((v.dtype, expected[key].dtype), []).append(key)
    stats.update(groups=0, verified=0)
    moved = {}
    for (source, target), keys in groups.items():
        if source not in (torch.float32, torch.bfloat16) or target not in (
            torch.float32,
            torch.bfloat16,
        ):
            raise ValueError(f"Unexpected inference weight type {source} -> {target}")
        buf, names, length = [], [], 0

        def send():
            nonlocal length
            if not buf:
                return
            cpu = torch.cat(buf)
            gpu = cpu.to(device=device, dtype=target, non_blocking=True)
            if verify:
                back = gpu.cpu()
            for key, offset, numel in names:
                moved[key] = gpu.narrow(0, offset, numel).view_as(state[key])
                if verify:
                    restored = back.narrow(0, offset, numel).view_as(state[key])
                    torch.testing.assert_close(
                        restored, state[key].to(target), atol=0, rtol=0
                    )
                    stats["verified"] += 1
            stats["groups"] += 1
            buf.clear()
            names.clear()
            length = 0

        for key in keys:
            v = state[key].reshape(-1)
            if length + v.numel() > 2**24:
                send()
            names.append((key, length, v.numel()))
            buf.append(v)
            length += v.numel()
            # 512-byte alignment even for the BF16 representation.
            if length % 256:
                count = 256 - length % 256
                buf.append(v.new_zeros(count))
                length += count
        send()
    if moved.keys() != expected.keys() or (
        verify and stats["verified"] != len(expected)
    ):
        raise ValueError("Incomplete inference checkpoint")
    return moved


def install(a, record, official):
    t = record["load"] = {}

    def create(self, cls):
        if not self.configs.load_strict:
            raise ValueError("No uninitialized parameters allowed")
        start = time.perf_counter()
        # The strict load fills every parameter, including learned constants.
        # Keep non-parameter constants created by the original constructor.
        orig = torch.nn.Linear.reset_parameters
        try:
            torch.nn.Linear.reset_parameters = lambda *_: None
            net = cls(self.configs)
        finally:
            torch.nn.Linear.reset_parameters = orig
        t["construct"] = time.perf_counter() - start
        return net

    def load(self):
        start = time.perf_counter()
        expected = self.model.state_dict()
        if a.model in ("mol1", "protenix2"):
            path = (
                a.weights_dir / "protenix-v2.pt"
                if a.model == "protenix2"
                else official.resolve_checkpoint(self.configs)
            )
            checkpoint = torch.load(
                path, map_location="cpu", mmap=True, weights_only=False
            )
            state = {
                k.removeprefix("module."): v for k, v in checkpoint["model"].items()
            }
        else:
            path = official.resolve_checkpoint_path(self.configs)
            keep = [
                m
                for m in official.OpenDDE.TRAINING_ONLY_MODULES
                if hasattr(self.model, m)
            ]
            state = official.inference_model_state(
                official.load_checkpoint_file(path), keep=keep
            )
        t["map"] = time.perf_counter() - start
        if state.keys() != expected.keys():
            raise ValueError("Incompatible checkpoint key set")
        start = time.perf_counter()
        if os.getenv("FF_GROUP_WEIGHTS", "1") == "1":
            moved = grouped_transfer(
                state, expected, self.device, t, os.getenv("FF_VERIFY_WEIGHTS") == "1"
            )
        else:
            moved = {
                k: v.to(device=self.device, dtype=expected[k].dtype, non_blocking=True)
                for k, v in state.items()
            }
        torch.npu.synchronize()
        t["copy"] = time.perf_counter() - start
        start = time.perf_counter()
        self.model.load_state_dict(moved, strict=True, assign=True)
        if any(
            v.device.type != "npu"
            for v in (*self.model.parameters(), *self.model.buffers())
        ):
            raise RuntimeError("A model tensor is missing on the target NPU")
        self.model.eval()
        t["bind"] = time.perf_counter() - start
        t["tensors"] = len(expected)
        print("Strict loader", t, flush=True)

    if a.model in ("mol1", "protenix2"):

        def init(self):
            self.model = create(
                self, official.Protenix if a.model == "protenix2" else official.Mol
            )

        official.InferenceRunner.init_model = init
    else:
        official.InferenceRunner._ff_create = create
    official.InferenceRunner.load_checkpoint = load
