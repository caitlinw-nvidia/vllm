# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark speculator lets a draft model set up its own sequential
sampling (`build_default_markov_sampling`) once its weights are loaded."""

from types import SimpleNamespace
from unittest import mock

import pytest

from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dspark


def _load(model) -> object:
    spec = object.__new__(dspark.DSparkSpeculator)
    spec.vllm_config = None
    spec.use_draft_logits = False
    spec.enable_adaptive_verification = False
    with mock.patch.object(dspark, "load_dspark_model", return_value=model):
        return spec.load_draft_model(object(), set())


@pytest.mark.parametrize("has_hook", [True, False])
def test_load_draft_model_builds_the_models_markov_sampling(has_hook: bool):
    model = SimpleNamespace(
        draft_id_to_target_id=None, model=SimpleNamespace(confidence_head=None)
    )
    if has_hook:
        model.build_default_markov_sampling = mock.Mock()
    assert _load(model) is model
    if has_hook:
        model.build_default_markov_sampling.assert_called_once_with()
