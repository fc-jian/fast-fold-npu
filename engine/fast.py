"""Ascend execution path for the pinned frameworks."""

import math
import os
import torch
import torch_npu  # noqa: F401

from policy import grid, midpoints, Streak, coefficient


def prepare(a, record):
    # Only strict inference loads can skip random weight initialization.
    if a.model == "mol1":
        import mol.model.triangular.layers as layers
        import mol.model.modules.primitives as primitives

        layers.trunc_normal_init_ = primitives.trunc_normal_init_ = (
            lambda *args, **kwargs: None
        )
    if a.model == "protenix2":
        import protenix.model.triangular.layers as layers
        import protenix.model.modules.primitives as primitives

        layers.trunc_normal_init_ = primitives.trunc_normal_init_ = (
            lambda *args, **kwargs: None
        )
    record["ops"] = {}


class Monitor:
    def __init__(self, model, a, record):
        self.model = model
        self.low, self.high = a.min_cycle, a.max_cycle
        self.record = record
        self.previous = None
        self.streak = Streak(self.low, self.high)
        record["convergence"] = []

    def __call__(self, step, z, chain):
        if step < self.low - 2 or step >= self.high or z.shape[0] < 2:
            return False
        logits = self.model.distogram_head(z).float()
        if logits.ndim != 3 or logits.shape[-1] != 96:
            raise ValueError(f"Unexpected residue distogram shape {logits.shape}")
        with torch.autocast("npu", enabled=False):
            if self.previous is None:
                self.bins = torch.tensor(midpoints(logits.shape[-1]), device=z.device)
                self.cross = (chain[:, None] != chain[None, :]).float()
                self.count = self.cross.sum()
                self.off_diagonal = 1.0 - torch.eye(len(chain), device=z.device)
            current = (logits.softmax(-1) * self.bins).sum(-1)
            if self.previous is None:
                self.previous = current
                return False
            diff = (current - self.previous).square()
            self.previous = current
            n = len(chain)
            whole = (diff * self.off_diagonal).sum() / (n * (n - 1))
            inter = torch.where(
                self.count > 0,
                (diff * self.cross).sum() / self.count.clamp_min(1),
                whole,
            )
            rms, cross = torch.stack((whole, inter)).sqrt().cpu().tolist()
        done = self.streak.check(step, rms, cross)
        entry = dict(
            step=step, rms=rms, cross=cross, streak=self.streak.stable, stop=done
        )
        print("FF distance", entry, flush=True)
        self.record["convergence"].append(entry)
        return done


class Schedule:
    def __init__(self, old, record):
        self.old = old
        self.record = record

    def __call__(self, N_step, device, dtype):
        s = self.old
        levels, prefix = grid(N_step, s.s_max, s.s_min, s.sigma_data)
        self.record["grid"] = dict(
            steps=N_step,
            stochastic=prefix,
            tail=N_step - prefix,
            final=levels[-1],
            base=200 if N_step in (128, 144) else N_step,
            update="exponential",
        )
        print("FF grid", self.record["grid"], flush=True)
        return torch.tensor(levels, device=device, dtype=torch.float32)


def sample(model_type, record, **kw):
    """Keep FP32 coordinate updates and the framework RNG. Use one shared trunk per seed."""
    dde = model_type == "opendde_v2"
    if dde:
        from opendde.model.generator import centre_random_augmentation as augment
    else:
        from mol.model.generator import centre_random_augmentation as augment
    import numpy as np

    count = kw["N_sample"]
    chunk = kw["diffusion_chunk_size"] or count
    coords = kw["input_feature_dict"]["atom_to_token_idx"].size(-1)
    device = kw["s_inputs"].device
    if kw["s_inputs"].ndim != 2:
        raise ValueError("Expected one seed without a model batch")
    seed = kw.get("rollout_seed")
    gen = (
        None if seed is None else torch.Generator(device=device).manual_seed(int(seed))
    )
    rng = None if seed is None else np.random.default_rng(int(seed))
    extra = {
        k: kw[k]
        for k in (
            "input_feature_dict",
            "s_inputs",
            "s_trunk",
            "z_trunk",
            "pair_z",
            "p_lm",
            "c_l",
            "enable_efficient_fusion",
            "projected_pair_biases",
            "inplace_safe",
        )
        if k in kw
    }
    extra["chunk_size"] = kw["attn_chunk_size"]
    denoise = kw["denoise_net"]
    levels = kw["noise_schedule"].float().cpu().tolist()
    plan = [
        coefficient(last, nxt, kw["gamma0"], kw["gamma_min"], kw["step_scale_eta"])
        for last, nxt in zip(levels, levels[1:])
    ]
    batches = []
    for start in range(0, count, chunk):
        size = min(chunk, count - start)
        shape = (size, coords, 3)

        def noise():
            return torch.randn(shape, device=device, dtype=torch.float32, generator=gen)

        x = levels[0] * noise()
        rot_args = dict(torch_generator=gen, numpy_rng=rng) if dde else {}
        for k, (t, coef) in enumerate(plan):
            moved = (
                augment(x_input_coords=x, N_sample=1, **rot_args).squeeze(-3).float()
            )
            amp = kw["noise_scale_lambda"] * math.sqrt(
                max(0.0, t * t - levels[k] * levels[k])
            )
            noisy = moved + amp * noise()
            t_hat = torch.full((size,), t, device=device, dtype=torch.float32)
            denoised = denoise(x_noisy=noisy, t_hat_noise_level=t_hat, **extra)
            x = noisy + coef * (noisy - denoised.float())
        batches.append(x)
    return torch.cat(batches, dim=0) if len(batches) > 1 else batches[0]


def verify_replay(stats, fn, static_out):
    if os.getenv("FF_CHECK_REPLAY") != "1" or stats["replays"] not in (1, 2, 4):
        return
    eager = fn()

    def tensors(x):
        return [x] if torch.is_tensor(x) else list(x)

    diff = []
    for captured, ref in zip(tensors(static_out), tensors(eager), strict=True):
        delta = (captured.float() - ref.float()).abs()
        diff.append(
            {"abs": float(delta.max()), "rms": float(delta.square().mean().sqrt())}
        )
        torch.testing.assert_close(captured, ref, rtol=0, atol=0)
    stats.setdefault("checks", []).append(diff)
    print("Replay verified", stats["replays"], diff, flush=True)


def wrap_trunk(net, record):
    original = net.forward
    stats = record["trunk_graph"] = dict(captures=0, replays=0, eager=0)
    state = None

    def forward(s, z, **kw):
        nonlocal state
        if stats["eager"] < 1 or kw.get("pair_mask") is not None:
            stats["eager"] += 1
            return original(s, z, **kw)
        if state is None:
            ss, zz = s.clone(), z.clone()
            torch.npu.synchronize()
            blocks = net._prep_blocks(**kw)
            segment = int(os.getenv("FF_GRAPH_BLOCKS", "64"))
            graphs = []
            stream = torch.npu.Stream()
            result = (ss, zz)
            before = dict(record["ops"])
            for i in range(0, len(blocks), segment):
                g = torch.npu.NPUGraph()
                with torch.npu.graph(
                    g, stream=stream, pool=graphs[0].pool() if graphs else None
                ):
                    for block in blocks[i : i + segment]:
                        result = block(*result)
                graphs.append(g)
                stats["captures"] += 1
                print("Captured trunk", i, len(blocks), flush=True)
            per_pass = {k: v - before.get(k, 0) for k, v in record["ops"].items()}
            state = (ss, zz, graphs, result, kw, per_pass)
        ss, zz, graphs, result, opts, per_pass = state
        if (
            opts != kw
            or s.shape != ss.shape
            or z.shape != zz.shape
            or s.dtype != ss.dtype
            or z.dtype != zz.dtype
        ):
            raise RuntimeError(
                "Unexpected change of trunk shape, type, or options during recycles"
            )
        if stats["replays"]:
            record["ops"].update(per_pass)
        ss.copy_(s)
        zz.copy_(z)
        for g in graphs:
            g.replay()
        stats["replays"] += 1
        before = record["ops"].copy()
        verify_replay(stats, lambda: original(s.clone(), z.clone(), **kw), result)
        record["ops"].clear()
        record["ops"].update(before)
        return result

    net.forward = forward


def wrap_denoiser(net, record, amp=True):
    original = net.forward
    graphs = {}
    amp = amp and os.environ.get("FF_DTYPE", "bf16") == "bf16"
    graph = os.environ.get("FF_GRAPH", "1") == "1"
    stats = record["denoiser"] = dict(
        amp=amp, graph=graph, captures=0, replays=0, eager=0
    )
    warmup = 0

    def forward(**kw):
        nonlocal warmup
        x, t = kw["x_noisy"], kw["t_hat_noise_level"]
        key = tuple(x.shape)
        with torch.autocast("npu", enabled=amp, dtype=torch.bfloat16):
            if not graph or warmup < 2:
                warmup += 1
                stats["eager"] += 1
                return original(**kw)
            if key not in graphs:
                sx, st = x.clone(), t.clone()
                static = dict(kw, x_noisy=sx, t_hat_noise_level=st)
                g = torch.npu.NPUGraph()
                torch.npu.synchronize()
                # torch.npu.graph() releases every unused allocator segment.
                # The explicit single-stream API lets us retain the cache
                # after warmup on bounded shapes with enough free memory.
                keep = (
                    os.getenv("FF_CAPTURE_CACHE", "1") == "1"
                    and record["tokens"] <= 1024
                    and x.numel() <= 5 * 20000 * 3
                    and torch.npu.mem_get_info()[0] >= 12 * 2**30
                )
                if keep:
                    stream = torch.npu.Stream()
                    with torch.npu.stream(stream):
                        g.capture_begin(capture_error_mode="global")
                        try:
                            result = original(**static)
                        finally:
                            g.capture_end()
                    stats["retained"] = stats.get("retained", 0) + 1
                else:
                    with torch.npu.graph(g):
                        result = original(**static)
                graphs[key] = (sx, st, g, result)
                stats["captures"] += 1
            sx, st, g, result = graphs[key]
            sx.copy_(x)
            st.copy_(t)
            g.replay()
            stats["replays"] += 1
            verify_replay(stats, lambda: original(**kw), result)
            return result

    net.forward = forward

    def clear():
        nonlocal warmup
        warmup = 0
        graphs.clear()

    return clear


def install(runner, a, record):
    model = runner.model
    if not runner.configs.load_strict:
        raise RuntimeError("Accelerated loading requires strict weights")
    if a.model == "opendde_v2":
        from opendde.model import opendde as impl

        if os.getenv("FF_EXP", "1") == "1" and hasattr(
            model, "structural_token_expander"
        ):
            import expand

            expand.install(model.structural_token_expander, record)
        if a.min_cycle < a.max_cycle:
            model._ff_stop = Monitor(model, a, record)
    else:
        from mol.model import mol as impl
    impl.sample_diffusion = lambda **kw: sample(a.model, record, **kw)
    model.inference_noise_scheduler = Schedule(model.inference_noise_scheduler, record)
    import diffusion_ops

    diffusion_ops.decoder(model.diffusion_module.atom_attention_decoder)
    resets = []
    if a.model == "opendde_v2":
        resets.append(diffusion_ops.static_layout(model.diffusion_module.normalize))
    if os.getenv("FF_DN", "1") == "1":
        import denoise

        # Keep the expanded-token denoiser in its original attention
        # precision. Rounding its score matrix can change candidate ranking.
        resets.append(
            denoise.install(
                model.diffusion_module, record, allow_mixed=a.model != "opendde_v2"
            )
        )
        if os.getenv("FF_SHARE", "1") == "1":
            import invariants

            resets.append(invariants.install(model.diffusion_module, record))
    resets.append(wrap_denoiser(model.diffusion_module, record))

    def new_seed():
        torch.npu.synchronize()
        for reset in reversed(resets):
            reset()
        if a.model == "opendde_v2" and a.min_cycle < a.max_cycle:
            model._ff_stop = Monitor(model, a, record)

    runner._ff_new_seed = new_seed
    if os.getenv("FF_PAIR", "1") == "1":
        from pair import accelerate

        accelerate(model, record)
    if os.getenv("FF_TRUNK_GRAPH", "0") == "1" and a.max_cycle > 1:
        wrap_trunk(model.pairformer_stack, record)
