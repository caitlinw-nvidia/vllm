# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight reload with locality-domain MoE weight shards, on the CPU: layerwise
reload skips the full-width weights a localized layer released, and
kernel-format reload is refused for a model with shards."""

from types import SimpleNamespace

import pytest
import torch

E = 2


def test_reload_copy_back_skips_released_weights():
    from vllm.model_executor.model_loader.reload import layerwise

    def released(shape):
        t = torch.zeros(shape, dtype=torch.uint8)
        t.untyped_storage().resize_(0)
        return torch.nn.Parameter(t, requires_grad=False)

    old_full, old_shard = released((E, 8, 4)), torch.nn.Parameter(torch.zeros(4))
    layer = torch.nn.Module()
    layer.w13_weight = released((E, 8, 4))
    layer.localized0_w13_weight = torch.nn.Parameter(torch.ones(4))
    layer.localized_freed_full_weight_names = ("w13_weight",)
    info = SimpleNamespace(
        kernel_tensors=(
            {"w13_weight": old_full, "localized0_w13_weight": old_shard},
            {},
        ),
        kernel_non_persistent_buffers=set(),
        loaded_weights=[],
    )
    layerwise._copy_and_restore_kernel_tensors(layer, info)
    assert layer.w13_weight is old_full and layer.localized0_w13_weight is old_shard
    assert torch.equal(old_shard, torch.ones(4))


def test_kernel_format_reload_is_rejected():
    from vllm.model_executor.model_loader.reload.inplace import reload_weights

    model = torch.nn.Sequential(torch.nn.Module())
    model[0].localized_shards = [{}, {}]
    config = SimpleNamespace(
        model_config=SimpleNamespace(), load_config=None, lora_config=None
    )
    with pytest.raises(NotImplementedError, match="checkpoint_format=True"):
        reload_weights(
            config,
            model,
            weights_iterator=iter([]),
            weights_path=None,
            is_checkpoint_format=False,
        )
