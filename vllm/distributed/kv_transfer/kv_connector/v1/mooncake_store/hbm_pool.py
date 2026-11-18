# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The MooncakeStoreConnector's hbm_pool: a GPU-memory segment mounted in the
store. With "segment_size": "auto" on a producer, the store takes the KV cache
budget beyond one max_model_len request
(`KVConnectorBase_V1.get_num_gpu_blocks_to_keep`)."""

from typing import Any

import vllm.envs as envs
from vllm.config import KVTransferConfig, VllmConfig
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

AUTO = "auto"


def get_hbm_pool(kv_transfer_config: KVTransferConfig) -> dict[str, Any] | None:
    """The connector's `hbm_pool` extra config, if VLLM_MOONCAKE_STORE_HBM_POOL=1.

    "auto" needs a kv_producer or kv_both store: it would cut a consumer's KV
    cache to one max_model_len request, so a consumer gives an explicit size.
    """
    pool = kv_transfer_config.kv_connector_extra_config.get("hbm_pool")
    if not pool:
        return None
    if not envs.VLLM_MOONCAKE_STORE_HBM_POOL:
        logger.warning_once(
            "Ignoring the Mooncake hbm_pool: set VLLM_MOONCAKE_STORE_HBM_POOL=1."
        )
        return None
    role = kv_transfer_config.kv_role
    if pool.get("segment_size") == AUTO and role not in ("kv_producer", "kv_both"):
        raise ValueError(
            f"hbm_pool segment_size 'auto' needs a kv_producer or kv_both "
            f"MooncakeStoreConnector, not {role}; give a consumer an explicit size."
        )
    return pool


def auto_hbm_pool_blocks_to_keep(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> int:
    """KV cache blocks an "auto" hbm_pool leaves to vLLM, given the plan from the
    whole budget: one max_model_len request's, the null block and one spare.

    With private block pools (VLLM_DRAFT_KV_POOL) the count is of the shared
    pool, so it covers one request's shared-pool blocks; the private pools keep
    their own blocks and memory.
    """
    if kv_cache_config.pool_num_blocks:
        per_request = sum(
            group.max_allocated_blocks_per_request(vllm_config)
            for group in kv_cache_config.kv_cache_groups
            if not group.host_resident and not group.pool_id
        )
    else:
        per_request = round(
            kv_cache_config.num_blocks
            / get_max_concurrency_for_kv_cache_config(vllm_config, kv_cache_config)
        )
    return min(per_request + 2, kv_cache_config.num_blocks)
