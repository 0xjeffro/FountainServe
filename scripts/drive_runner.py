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
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardBatch, ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
import time

class DummyTreeCache(SimpleNamespace):
    def supports_swa(self): return False
    def supports_mamba(self): return False
    def supports_prefix_sharing(self): return True
    def evict(self, params): pass
    def maybe_hand_to_session(self, req): pass


class AttrSpy:
    """Wraps an object and records every attribute read from it (reads/writes pass through)."""

    def __init__(self, obj):
        self.__dict__["_obj"] = obj
        self.__dict__["_seen"] = {}

    def __getattr__(self, name):
        value = getattr(self._obj, name)
        self._seen.setdefault(name, value)
        return value

    def __setattr__(self, name, value):  # writes go straight to the real object
        setattr(self._obj, name, value)

    def report(self, title):
        print(f"--- {title}: {len(self._seen)} attributes read ---")
        for name, v in self._seen.items():
            if isinstance(v, torch.Tensor):
                v = f"Tensor{tuple(v.shape)} {v.dtype}"
            print(f"  {name:40s} {str(v)[:60]}")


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

    # Run only one mode per process: the KV allocator is stateful, so running 0b after 0a
    # would get different page-table rows / KV slots and could hide bugs behind 0a's KV.
    mode = sys.argv[2] if len(sys.argv) > 2 else "0a"

    # Same fake prompts for both modes, so their output tokens can be compared.
    batch_size, input_len = 4, 32
    np.random.seed(0)
    input_ids = np.random.randint(0, 10000, (batch_size, input_len), dtype=np.int32)

    if mode == "0a":
        run_0a(runner, input_ids)
    elif mode == "0b":
        run_0b(runner, input_ids)
    else:
        raise ValueError(f"unknown mode: {mode}")


def run_0a(runner, input_ids) -> None:
    """Milestone 0a: drive ModelRunner through Req / ScheduleBatch."""
    # Create a batch of fake requests as input for prefill.
    batch_size = len(input_ids)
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

    spy = AttrSpy(batch)
    forward_batch = ForwardBatch.init_new(spy, runner, return_hidden_states_before_norm=False)
    spy.report("prefill")
    print("========================")
    for name in ["input_ids", "positions", "seq_lens", "req_pool_indices", "out_cache_loc", "extend_prefix_lens",
                 "extend_seq_lens"]:
        v = getattr(forward_batch, name)
        print(f"{name:20s}", tuple(v.shape), v.tolist()[:8], "...")
    print("mode:", forward_batch.forward_mode, "tokens:", forward_batch.input_ids.shape)
    print("========================")
    """
    input_ids            (128,) [2732, 9845, 3264, 4859, 9225, 7891, 4373, 5874] ...
    positions            (128,) [0, 1, 2, 3, 4, 5, 6, 7] ...
    seq_lens             (4,) [32, 32, 32, 32] ...
    req_pool_indices     (4,) [4093, 4094, 4095, 4096] ...
    out_cache_loc        (128,) [1, 2, 3, 4, 5, 6, 7, 8] ...
    extend_prefix_lens   (4,) [0, 0, 0, 0] ...
    extend_seq_lens      (4,) [32, 32, 32, 32] ...
    mode: 1 tokens: torch.Size([128])
    """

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
            if step == 0:
                spy = AttrSpy(batch)
                fb = ForwardBatch.init_new(spy, runner, return_hidden_states_before_norm=False)
                spy.report("decode")
            else:
                fb = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
            logits_output = runner.forward(fb).logits_output
            tokens = runner.sample(logits_output, fb)

            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            outputs.append(tokens.tolist())
            if step == 0:
                print("******************")
                print("mode:", fb.forward_mode.name, "seq_lens:", fb.seq_lens.tolist())
                for name in ["input_ids", "positions", "seq_lens", "req_pool_indices", "out_cache_loc"]:
                    v = getattr(fb, name)
                    print(f"  decode {name:18s}", tuple(v.shape), v.tolist())
                print("******************")
            print(f"decode step {step}: {ms:.2f} ms")

    print("req0 tokens:", [o[0] for o in outputs])


def _short(t, head=2) -> str:
    """Format a 1-D tensor as [a, b, ... z] for compact printing."""
    v = t.tolist()
    if len(v) <= head + 1:
        return str(v)
    return "[" + ", ".join(map(str, v[:head])) + f", ... {v[-1]}] (len {len(v)})"


def run_0b(runner, input_ids) -> None:
    """Milestone 0b: build ForwardBatch manually, without Req / ScheduleBatch."""
    batch_size, input_len = input_ids.shape

    # page-table rows, one per request
    req_pool_indices = runner.req_to_token_pool.alloc_rows(batch_size)

    # KV slots for every prompt token
    out_cache_loc = runner.token_to_kv_pool_allocator.alloc(batch_size * input_len)

    # write slots into the page table: row i, positions 0..input_len-1
    for i, req_pool_idx in enumerate(req_pool_indices):
        runner.req_to_token_pool.req_to_token[req_pool_idx, :input_len] = out_cache_loc[i * input_len:(i + 1) * input_len]

    print("req_pool_indices:", req_pool_indices)
    print("out_cache_loc:", _short(out_cache_loc))
    for i, req_pool_idx in enumerate(req_pool_indices):
        print(f"page table req{i} (row {req_pool_idx}):",
              _short(runner.req_to_token_pool.req_to_token[req_pool_idx, :input_len]))

    # ---- fake batch for prefill ----
    # Stands in for ScheduleBatch: provides only the attributes ForwardBatch.init_new reads
    # (found with AttrSpy in 0a); everything else reads as None.
    device = runner.device
    seq_lens = [input_len] * batch_size

    class Fake(SimpleNamespace):
        def __getattr__(self, name):  # any attribute we didn't set reads as None
            return None

    batch = Fake(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.tensor(input_ids.reshape(-1), dtype=torch.int64, device=device),
        req_pool_indices=torch.tensor(req_pool_indices, dtype=torch.int64, device=device),
        req_pool_indices_cpu=torch.tensor(req_pool_indices, dtype=torch.int64),
        out_cache_loc=out_cache_loc,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64, device=device),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        orig_seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        seq_lens_sum=sum(seq_lens),
        extend_lens=seq_lens,
        prefix_lens=[0] * batch_size,
        extend_num_tokens=sum(seq_lens),
        extend_logprob_start_lens=seq_lens,
        multimodal_inputs=[None] * batch_size,
        # init_new also reads per-request fields (rid, lora_id, token_type_ids, ...), so reqs are Fake too
        reqs=[Fake(rid=i, lora_id=None, extend_end=input_len, full_untruncated_fill_ids=input_ids[i])
              for i in range(batch_size)],
        spec_algorithm=SpeculativeAlgorithm.NONE,
        return_hidden_states_mode=CaptureHiddenMode.NULL,  # must be the enum, not int 0
        dp_prefill_cuda_graph_max_prefix_len=0,
    )
    fb = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
    with torch.no_grad():
        logits_output = runner.forward(fb).logits_output
    next_token_ids = logits_output.next_token_logits.argmax(-1)  # greedy, no sampling_info needed
    print("prefill next tokens:", next_token_ids.tolist())


    # ---- decode: one new token per request per step ----
    outputs = [next_token_ids.tolist()]
    tokens = next_token_ids
    req_pool_indices_t = batch.req_pool_indices
    with torch.no_grad():
        for step in range(15):
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            # bookkeeping: 1 slot per request, written at column = current length
            positions = torch.tensor(seq_lens, dtype=torch.int64, device=device)   # before +1
            slots = runner.token_to_kv_pool_allocator.alloc(batch_size)
            runner.req_to_token_pool.req_to_token[req_pool_indices_t, positions] = slots.to(torch.int32)
            seq_lens = [n + 1 for n in seq_lens]

            batch = Fake(
                forward_mode=ForwardMode.DECODE,
                input_ids=tokens.to(torch.int64),
                req_pool_indices=req_pool_indices_t,
                out_cache_loc=slots,
                seq_lens=torch.tensor(seq_lens, dtype=torch.int64, device=device),
                seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
                orig_seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
                multimodal_inputs=[None] * batch_size,
                reqs=[Fake(rid=i, lora_id=None) for i in range(batch_size)],
                spec_algorithm=SpeculativeAlgorithm.NONE,
                return_hidden_states_mode=CaptureHiddenMode.NULL,
                dp_prefill_cuda_graph_max_prefix_len=0,
            )
            fb = ForwardBatch.init_new(batch, runner, return_hidden_states_before_norm=False)
            logits_output = runner.forward(fb).logits_output
            tokens = logits_output.next_token_logits.argmax(-1)

            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            outputs.append(tokens.tolist())
            if step == 0:
                for name in ["input_ids", "positions", "seq_lens", "req_pool_indices", "out_cache_loc"]:
                    print(f"  decode {name:18s}", getattr(fb, name).tolist())
            print(f"decode step {step}: {ms:.2f} ms")

    print("req0 tokens:", [o[0] for o in outputs])


if __name__ == '__main__':
    main()
