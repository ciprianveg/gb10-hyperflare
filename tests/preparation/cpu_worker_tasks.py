"""Importable CPU-only exception-note test for Torch's real subprocess transport."""
from unittest.mock import patch


def fail_context_without_cuda():
    from ignition.preparation import compile_pool
    with patch.object(compile_pool.runtime_patches, "apply"), \
         patch.object(compile_pool.torch.cuda, "set_device", side_effect=ValueError("CPU simulated context failure")):
        compile_pool._initialize_context("cuda:0", 1, False)
