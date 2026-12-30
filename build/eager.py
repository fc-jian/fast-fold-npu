"""Build an optional single-device import path for the pinned torch_npu wheel.

Keep the wheel's sources and normal entry points intact. The fast bytecode
index can skip training, sharding and compiler registration in the isolated
inference process. All ordinary NPU initialization, device checks, eager
operators, explicit graph capture and shutdown are still executed.
"""

import ast
from hashlib import sha256

# Include only the exact inputs reviewed for this wheel. A new wheel must
# undergo a fresh review and device test before using this optimization.
SOURCES = {
    "torch_npu": "f10b56a01beafbf229451fac72f27ff1da746eb8a22f4a7e29f42431bd973be0",
    "torch_npu.utils": "af0702b3bb0e4107dc1768623e77aad49a9b166ba37f415b4714f287fa2e1a0d",
    "torch_npu.distributed": "a0c0dde9cc7c0cdb12dabf8d061fc08ac7aaa589888569761e4c27b1a78c6930",
    "torch_npu.npu": "dc6b6763a6127c0a057a5e5f4f962bc94182e8a0697b446d5a8faeab35c9b058",
}
HOOKS = {
    "add_dynamo_methods",
    "add_optim_method",
    "_inductor_register_device_op_overrides",
    "_apply_npugraph_tree_methods",
    "npu_patch_meta",
    "_apply_sharded_grad_scaler_patch",
    "_apply_fsdp_patch",
    "_register_ops_under_dtensor_rules",
    "_dynamo_register_interface_for_device",
    "_patch_npu_trace_rules",
}


def lazy_backward(name):
    # Keep both public backward helpers available. They import a Dynamo
    # decorator and belong to the training path.
    return ast.parse(
        f"def {name}(*args, **kwargs):\n"
        f"    from .deterministic import {name} as implementation\n"
        "    return implementation(*args, **kwargs)\n"
    ).body[0]


def registration(node):
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id in HOOKS
    )


def adapt(key, node):
    if isinstance(node, ast.ImportFrom):
        if key == "torch_npu" and node.module == "torch.distributed.fsdp":
            # The eager device patch relies on this transitive import.
            return [
                ast.copy_location(
                    ast.parse("import torch.distributed.nn.functional").body[0], node
                )
            ]
        if key == "torch_npu.npu" and node.module == "deterministic":
            return [lazy_backward(alias.name) for alias in node.names]
        skip = HOOKS
        if key == "torch_npu.distributed" and node.module == key:
            skip = {"fsdp", "tensor"}
        if key == "torch_npu.npu" and not node.module:
            skip = {"npugraph_ex"}
        node.names = [a for a in node.names if a.name not in skip]
        if not node.names:
            return []
    if key == "torch_npu":
        if isinstance(node, ast.Import):
            node.names = [
                a
                for a in node.names
                if a.name not in {"torch_npu.dynamo", "torch_npu.optim"}
            ]
            if not node.names:
                return []
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_class_patches":
            node.body = [s for s in node.body if not registration(s)]
        if registration(node):
            return []
    return [node]


def eager_code(key, source, filename):
    if sha256(source).hexdigest() != SOURCES[key]:
        raise ValueError(f"Unreviewed torch_npu source for {key}")
    tree = ast.parse(source, filename=filename)
    tree.body = [stmt for node in tree.body for stmt in adapt(key, node)]
    return compile(ast.fix_missing_locations(tree), filename, "exec", dont_inherit=True)
