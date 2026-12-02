import sys
from sglang.srt.server_args import ServerArgs
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.server_args import PortArgs
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.distributed import bootstrap
from sglang.srt.runtime_context import (
    SpawnRanks,
    get_device,
    get_model,
    get_schedule,
    publish,
    spawn_world_rank,
)
from sglang.srt.model_executor.model_runner import ModelRunner

from array import array
import numpy as np
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.sampling.sampling_params import SamplingParams

from types import SimpleNamespace
import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
import time

class DummyTreeCache(SimpleNamespace):
    def supports_swa(self): return False
    def supports_mamba(self): return False
    def supports_prefix_sharing(self): return True
    def evict(self, params): pass
    def maybe_hand_to_session(self, req): pass

def main() -> None:
    server_args = ServerArgs(
        model_path=sys.argv[1],
        load_format="dummy",
        skip_tokenizer_init=True,
        cuda_graph_max_bs_decode=64,
        random_seed=0,
    )
    print("before:", server_args.attention_backend)
    server_args.resolve_once()  # Let SGLang derive config from the environment (attention_backend, page_size, mem_fraction_static, etc.)

    # Values derived by resolve_once() are not written back to the original fields; they are recorded in server_args._resolved_overrides
    # for source, declared in server_args._resolved_overrides:
    #     print(f"[{source}]")
    #     for k, v in declared.items():
    #         print(f"    {k} = {v!r}")

    # resolving_view reads these two places together
    cfg = resolving_view(server_args)

    # Sets up the process environment before CUDA / NCCL initialization
    _set_envs_and_config(server_args)
    print("after: ", cfg.attention_backend, cfg.page_size, cfg.mem_fraction_static)

    # TokenizerManager, Scheduler and Detokenizer processes talk to each other over ZMQ.
    # Main fields of port_args: tokenizer_ipc_name, scheduler_input_ipc_name, detokenizer_ipc_name: the inbox address of each of the three processes;
    # also rpc_ipc_name, metrics_ipc_name: the address for Engine to make RPC calls to Scheduler, and the address for reporting metrics.
    # nccl_port: the TCP port used to initialize torch.distributed. This script only uses this one.
    port_args = PortArgs.init_new(server_args)
    print("nccl_port:", port_args.nccl_port)

    # Publish the resolved config as process-wide global config readable from anywhere in the process
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=0, pp_rank=0),
            gpu_id=0,
        ),
    )
    print("page_size from global:", get_schedule().page_size)

    # Init process-global kernel configs (GEMM / MoE backend selection).
    initialize_moe_config()
    initialize_fp8_gemm_config()
    initialize_bf16_gemm_config()
    initialize_fp4_gemm_config()

    model_config = ModelConfig.from_server_args(server_args)
    print("layers:", model_config.num_hidden_layers, "vocab:", model_config.vocab_size)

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
    print("max_total_num_tokens:", runner.max_total_num_tokens)

    runner.init_cuda_graphs()
    print("decode graph bs:", runner.decode_cuda_graph_capture_bs)

    # Create a batch of fake requests as input for prefill.
    batch_size, input_len = 4, 32
    np.random.seed(0)
    input_ids = np.random.randint(0, 10000, (batch_size, input_len), dtype=np.int32)
    sampling_params = SamplingParams(temperature=0, max_new_tokens=16)

    reqs = []
    for i in range(batch_size):
        req = Req(
            rid=i,
            origin_input_text="",
            origin_input_ids=array("q", input_ids[i]),
            sampling_params=sampling_params,
        )

        # Normally the Scheduler fills these when it picks a request for a batch.
        # We bypass the Scheduler, so set them manually:
        req.full_untruncated_fill_ids = req.origin_input_ids  # all tokens so far = prompt (nothing generated yet)
        req.logprob_start_len = -1  # don't compute/return logprobs
        req.extend_end = len(
            req.origin_input_ids)  # prefill the whole prompt in one round (no chunking, no prefix cache)

        reqs.append(req)
    print("reqs:", len(reqs), "first ids:", list(reqs[0].origin_input_ids[:5]))

    tree_cache = DummyTreeCache(
        page_size=get_schedule().page_size,
        device=runner.device,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
    )
    batch = ScheduleBatch.init_new(
        reqs=reqs,
        req_to_token_pool=runner.req_to_token_pool,
        token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator,
        tree_cache=tree_cache,
        model_config=runner.model_config,
        enable_overlap=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
    )
    batch.prepare_for_extend()
    if batch.input_ids is None and batch.prefill_input_ids_cpu is not None:
        batch.input_ids = batch.prefill_input_ids_cpu.to(batch.device, non_blocking=True)
        batch.prefill_input_ids_cpu = None

    forward_batch = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
    print("mode:", forward_batch.forward_mode, "tokens:", forward_batch.input_ids.shape)

    with torch.no_grad():
        logits_output = runner.forward(forward_batch).logits_output
        next_token_ids = runner.sample(logits_output, forward_batch)
    print("prefill next tokens:", next_token_ids.tolist())

    outputs = [next_token_ids.tolist()]
    tokens = next_token_ids
    with torch.no_grad():
        for step in range(15):
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            batch.input_ids = tokens.to(torch.int64)
            batch.prepare_for_decode()
            fb = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
            logits_output = runner.forward(fb).logits_output
            tokens = runner.sample(logits_output, fb)

            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            outputs.append(tokens.tolist())
            if step == 0:
                print("mode:", fb.forward_mode.name, "seq_lens:", fb.seq_lens.tolist())
            print(f"decode step {step}: {ms:.2f} ms")

    print("req0 tokens:", [o[0] for o in outputs])

if __name__ == '__main__':
    main()