# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import time

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families
from vllm import SamplingParams
from vllm.transformers_utils.utils import maybe_model_redirect
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import RemotePDServer, VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.kv_pool_watch import build_pool_prompts
from tests.e2e.pull_request.utils import assert_valid_generation_outputs

PD_MODEL = "Qwen/Qwen3.5-0.8B"


@pytest.mark.parametrize("cache_mode", ["none", "align"])
@pytest.mark.parametrize("num_spec,defer_flush", [(4, False), (7, True)], ids=["immediate-mtp4", "deferred-mtp7"])
def test_qwen36_recoverssm_matches_mtp_baseline_and_graph(cache_mode, num_spec, defer_flush):
    prompts = ["What is 17 times 23?", "Explain why the sky is blue.", "Write a Python function to reverse a list."]
    if cache_mode == "align":
        prefix = "This is shared background context for the following question. " * 128
        prompts = [prefix + prompt for prompt in prompts]
    sampling_params = SamplingParams(temperature=0.0, max_tokens=64)
    reuse_prompts = prompts if cache_mode == "align" else list(reversed(prompts))
    for use_replayssm, eager in [(False, True), (True, True), (True, False)]:
        with VllmRunner(
            "Qwen/Qwen3.6-35B-A3B",
            tensor_parallel_size=4,
            dtype="bfloat16",
            mamba_ssm_cache_dtype="float32",
            mamba_cache_mode=cache_mode,
            enable_prefix_caching=cache_mode == "align",
            use_replayssm=use_replayssm,
            speculative_config={"method": "mtp", "num_speculative_tokens": num_spec},
            additional_config={"replayssm_config": {"defer_flush": defer_flush and use_replayssm}},
            enforce_eager=eager,
            max_model_len=4096,
            max_num_seqs=8,
            max_num_batched_tokens=1024,
            gpu_memory_utilization=0.9,
        ) as runner:
            model = runner.model
            vocab_size = model.llm_engine.model_config.get_vocab_size()
            result = model.generate(prompts, sampling_params)
            # Repeat requests to exercise slot reuse and prefix caching.
            reused = model.generate(reuse_prompts, sampling_params)

        assert_valid_generation_outputs(result, len(prompts), vocab_size)
        assert_valid_generation_outputs(reused, len(reuse_prompts), vocab_size)


def _pd_completion(port, prompt, *, max_tokens, **kwargs):
    response = requests.post(
        f"http://127.0.0.1:{port}/v1/completions",
        json={
            "model": PD_MODEL,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0,
            "return_token_ids": True,
            **kwargs,
        },
        timeout=180,
    )
    response.raise_for_status()
    result = response.json()
    assert len(result["choices"][0]["token_ids"]) == max_tokens
    return result


def _decode_counters(port):
    response = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=10)
    response.raise_for_status()
    counters = {"vllm:external_prefix_cache_hits_total": 0, "vllm:spec_decode_num_drafts_total": 0}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name in counters:
                counters[sample.name] += sample.value
    return counters


@pytest.mark.e2e_model(PD_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="mtp,prefix_caching",
    parallel="TP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="BF16",
    graph_mode="eager",
)
@wait_until_npu_memory_free()
def test_qwen35_deferred_recoverssm_mooncake_pull_matches_local():
    prefill_port, decode_port = get_open_port(), get_open_port()
    chunk_size = 1024
    common_args = [
        maybe_model_redirect(PD_MODEL),
        "--served-model-name",
        PD_MODEL,
        "--tensor-parallel-size",
        "2",
        "--dtype",
        "bfloat16",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--enable-prefix-caching",
        "--mamba-cache-mode",
        "align",
        "--no-disable-hybrid-kv-cache-manager",
        "--use-replayssm",
        "--additional-config",
        json.dumps({"replayssm_config": {"defer_flush": True}}),
        "--speculative-config",
        json.dumps({"method": "mtp", "num_speculative_tokens": 4}),
        "--enforce-eager",
        "--max-model-len",
        "2048",
        "--enable-chunked-prefill",
        "--max-num-batched-tokens",
        str(chunk_size),
        "--max-num-seqs",
        "4",
    ]
    # TP2 uses two adjacent worker handshake ports and a scheduler port per endpoint.
    servers = [
        [
            *common_args,
            "--port",
            str(port),
            "--kv-transfer-config",
            json.dumps(
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": role,
                    "kv_port": kv_port,
                    "kv_load_failure_policy": "fail",
                }
            ),
        ]
        for port, role, kv_port in ((prefill_port, "kv_producer", 26780), (decode_port, "kv_consumer", 26980))
    ]
    # P receives one chunk after truncation. The cold local request below also
    # crosses a prefill chunk boundary before consuming the final prompt token.
    prompt, _ = build_pool_prompts(chunk_size + 1)
    output_tokens = 16
    with RemotePDServer(servers, env_dict={"VLLM_USE_V2_MODEL_RUNNER": "1"}):
        prefill = _pd_completion(prefill_port, prompt, max_tokens=1, kv_transfer_params={"do_remote_decode": True})
        transfer = prefill["kv_transfer_params"]
        assert transfer["do_remote_prefill"] and any(transfer["remote_block_ids"])
        assert transfer["remote_num_prompt_tokens"] == len(prompt) - 1
        before = _decode_counters(decode_port)
        decoded = _pd_completion(decode_port, prompt, max_tokens=output_tokens, kv_transfer_params=transfer)
        # Engine stats may be published after the completion has been returned.
        deadline = time.monotonic() + 15
        after = _decode_counters(decode_port)
        while any(after[key] <= before[key] for key in before) and time.monotonic() < deadline:
            time.sleep(0.25)
            after = _decode_counters(decode_port)
        assert all(after[key] > before[key] for key in before), (before, after)
        # A distinct cache salt forces D to prefill the reference locally.
        expected = _pd_completion(decode_port, prompt, max_tokens=output_tokens, cache_salt="cold-local-reference")
        assert decoded["choices"][0]["token_ids"] == expected["choices"][0]["token_ids"]
