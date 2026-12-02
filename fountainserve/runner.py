"""Bring up a standalone SGLang ModelRunner without the whole server.

Follows sglang/benchmark/one_batch.py.
"""

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed import bootstrap
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_device,
    publish,
    spawn_world_rank,
)


def build_runner(**server_args_kwargs) -> ModelRunner:

    server_args = ServerArgs(**server_args_kwargs)
    server_args.resolve_once()

    cfg = resolving_view(server_args)

    _set_envs_and_config(server_args)

    port_args = PortArgs.init_new(server_args)

    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0),
            gpu_id=0,
        ),
    )

    initialize_moe_config()
    initialize_fp8_gemm_config()
    initialize_bf16_gemm_config()
    initialize_fp4_gemm_config()

    model_config = ModelConfig.from_server_args(server_args)

    bootstrap.init_parallel_runtime(
        server_args=server_args,
        device=get_device().device,
        dist_port=port_args.nccl_port,
    )
    bootstrap.init_layer_runtime(model_config=model_config)

    runner = ModelRunner(
        model_config=model_config,
        mem_fraction_static=cfg.mem_fraction_static,
        gpu_id=0,
        nccl_port=port_args.nccl_port,
        server_args=server_args,
    )
    runner.alloc_memory_pool()
    runner.init_attention_backends()

    runner.init_cuda_graphs()

    return runner
