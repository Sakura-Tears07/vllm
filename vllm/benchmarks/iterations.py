# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
r"""Batch iteration benchmark for precise prefill/decode phase measurement.

On the server side, run:
    vllm serve <your_model> --profiler-config.profiler torch \
        --profiler-config.torch_profiler_dir /path/to/traces

On the client side, run:
    vllm bench iterations \
        --endpoints host1:8000,host2:8000 \
        --context-len 512,1024,2048 \
        --input-len 128,256 \
        --batch-size 1,4,8 \
        --mode prefill \
        --iterations 10 \
        --profile \
        --model <your_model>

This benchmark uses sleep(level=0) to pause scheduling, queues requests,
then resumes scheduling to measure precise batch execution times.
"""

import argparse
import asyncio
import itertools
import json
import os
import time
from dataclasses import asdict, dataclass

import aiohttp
import numpy as np

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass
class BenchmarkConfig:
    """Configuration for the iterations benchmark."""

    endpoints: list[str]
    context_lens: list[int]
    input_lens: list[int]
    batch_sizes: list[int]
    mode: str  # "prefill" or "decode"
    iterations: int
    profile: bool
    model: str


@dataclass
class IterationResult:
    """Result of a single benchmark iteration."""

    endpoint: str
    context_len: int
    input_len: int
    batch_size: int
    iteration: int
    latency_ms: float
    tokens_per_second: float
    prompt_tokens: int
    completion_tokens: int


class EndpointRotator:
    """Round-robin endpoint selection (matches disagg_benchmarks pattern)."""

    def __init__(self, endpoints: list[str]):
        self.endpoints = [self._normalize(e) for e in endpoints]
        self.cycle = itertools.cycle(self.endpoints)

    def _normalize(self, endpoint: str) -> str:
        """Ensure endpoint has http:// prefix."""
        if not endpoint.startswith(("http://", "https://")):
            return f"http://{endpoint}"
        return endpoint.rstrip("/")

    def next(self) -> str:
        return next(self.cycle)

    def all(self) -> list[str]:
        return self.endpoints


async def call_debug_endpoint(
    session: aiohttp.ClientSession,
    rotator: EndpointRotator,
    path: str,
    params: dict | None = None,
) -> None:
    """Call debug endpoint on ALL endpoints (for sleep/wake_up/profile)."""
    tasks = [
        session.post(f"{endpoint}{path}", params=params) for endpoint in rotator.all()
    ]
    responses = await asyncio.gather(*tasks, return_exceptions=True)
    for endpoint, resp in zip(rotator.all(), responses):
        if isinstance(resp, Exception):
            logger.warning("Failed to call %s%s: %s", endpoint, path, resp)
        else:
            await resp.read()  # Consume response body


def build_prompt(context_len: int, input_len: int, mode: str) -> str:
    """Build prompt with specified context and input lengths.

    For prefill mode: we want to measure prefill of input_len tokens.
    For decode mode: we want context_len prefilled, then decode input_len tokens.
    """
    # Use a simple repeating pattern to approximate token count
    # "hello " is roughly 1-2 tokens depending on tokenizer
    # For prefill: input itself is what we're measuring
    # For decode: need context pre-filled
    num_words = input_len // 2 if mode == "prefill" else context_len // 2

    return "hello " * max(1, num_words)


def count_tokens(response_data: dict) -> tuple[int, int]:
    """Extract token counts from completion response."""
    usage = response_data.get("usage", {})
    return usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)


async def run_single_iteration(
    session: aiohttp.ClientSession,
    config: BenchmarkConfig,
    rotator: EndpointRotator,
    context_len: int,
    input_len: int,
    batch_size: int,
) -> tuple[float, int, int]:
    """Run one iteration: sleep → queue requests → wake → measure."""

    # 1. Pause scheduling on ALL endpoints
    await call_debug_endpoint(session, rotator, "/debug/sleep", {"level": "0"})

    # 2. Build and send requests (round-robin across endpoints)
    tasks = []
    for _ in range(batch_size):
        endpoint = rotator.next()
        prompt = build_prompt(context_len, input_len, config.mode)
        max_tokens = 1 if config.mode == "prefill" else input_len

        task = session.post(
            f"{endpoint}/v1/completions",
            json={
                "model": config.model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "stream": False,
            },
        )
        tasks.append(task)

    # 3. Resume scheduling on ALL endpoints and time the batch
    start = time.perf_counter()
    await call_debug_endpoint(session, rotator, "/debug/wake_up")
    responses = await asyncio.gather(*tasks)
    elapsed_ms = (time.perf_counter() - start) * 1000

    # 4. Count tokens
    total_prompt_tokens = 0
    total_completion_tokens = 0
    for resp in responses:
        try:
            data = await resp.json()
            prompt_tokens, completion_tokens = count_tokens(data)
            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens
        except Exception as e:
            logger.warning("Failed to parse response: %s", e)

    return elapsed_ms, total_prompt_tokens, total_completion_tokens


async def fetch_traces(
    session: aiohttp.ClientSession,
    rotator: EndpointRotator,
    prefix: str,
    output_dir: str,
) -> list[str]:
    """Download trace files from all endpoints."""
    os.makedirs(output_dir, exist_ok=True)
    downloaded = []

    for i, endpoint in enumerate(rotator.all()):
        try:
            resp = await session.get(f"{endpoint}/debug/traces")
            data = await resp.json()

            for trace_file in data.get("traces", []):
                if prefix in trace_file:
                    trace_resp = await session.get(
                        f"{endpoint}/debug/traces/{trace_file}"
                    )
                    local_path = os.path.join(output_dir, f"endpoint{i}_{trace_file}")
                    with open(local_path, "wb") as f:
                        f.write(await trace_resp.read())
                    logger.info("Downloaded: %s", local_path)
                    downloaded.append(local_path)
        except Exception as e:
            logger.warning("Failed to fetch traces from %s: %s", endpoint, e)

    return downloaded


async def run_benchmark(config: BenchmarkConfig) -> list[IterationResult]:
    """Main benchmark loop with parameter sweeping."""

    rotator = EndpointRotator(config.endpoints)
    results: list[IterationResult] = []

    connector = aiohttp.TCPConnector(
        limit=0,  # No limit
        ttl_dns_cache=300,
        keepalive_timeout=60,
    )

    async with aiohttp.ClientSession(connector=connector) as session:
        # Start profiling if requested
        prefix = None
        if config.profile:
            prefix = f"{config.mode}_{int(time.time())}"
            await call_debug_endpoint(
                session, rotator, "/debug/profile/start", {"prefix": prefix}
            )
            logger.info("Started profiling with prefix: %s", prefix)

        # Sweep all parameter combinations
        param_combos = list(
            itertools.product(
                config.context_lens,
                config.input_lens,
                config.batch_sizes,
            )
        )

        total_iterations = len(param_combos) * config.iterations
        logger.info(
            "Running %d parameter combinations x %d iterations = %d total",
            len(param_combos),
            config.iterations,
            total_iterations,
        )

        for ctx_len, in_len, batch_size in param_combos:
            logger.info(
                "Running: mode=%s, ctx=%d, input=%d, batch=%d",
                config.mode,
                ctx_len,
                in_len,
                batch_size,
            )

            for iteration in range(config.iterations):
                (
                    elapsed_ms,
                    prompt_tokens,
                    completion_tokens,
                ) = await run_single_iteration(
                    session,
                    config,
                    rotator,
                    ctx_len,
                    in_len,
                    batch_size,
                )

                total_tokens = prompt_tokens + completion_tokens
                tokens_per_second = (
                    total_tokens / (elapsed_ms / 1000) if elapsed_ms > 0 else 0
                )

                results.append(
                    IterationResult(
                        endpoint=",".join(rotator.all()),
                        context_len=ctx_len,
                        input_len=in_len,
                        batch_size=batch_size,
                        iteration=iteration,
                        latency_ms=elapsed_ms,
                        tokens_per_second=tokens_per_second,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                )

                logger.debug(
                    "  Iteration %d: %.2fms, %.2f tok/s",
                    iteration,
                    elapsed_ms,
                    tokens_per_second,
                )

        # Stop profiling and fetch traces
        if config.profile and prefix:
            await call_debug_endpoint(session, rotator, "/debug/profile/stop")
            logger.info("Stopped profiling")
            await fetch_traces(session, rotator, prefix, "traces")

    return results


def print_results_summary(results: list[IterationResult]) -> None:
    """Print a summary of benchmark results."""
    if not results:
        logger.warning("No results to summarize")
        return

    # Group by parameter combination
    groups: dict[tuple, list[IterationResult]] = {}
    for r in results:
        key = (r.context_len, r.input_len, r.batch_size)
        if key not in groups:
            groups[key] = []
        groups[key].append(r)

    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS SUMMARY")
    print("=" * 80)
    print(
        f"{'Context':>10} {'Input':>10} {'Batch':>10} "
        f"{'Latency (ms)':>15} {'Tokens/s':>15}"
    )
    print("-" * 80)

    for key in sorted(groups.keys()):
        group = groups[key]
        latencies = [r.latency_ms for r in group]
        tokens_per_sec = [r.tokens_per_second for r in group]

        ctx_len, in_len, batch_size = key
        print(
            f"{ctx_len:>10} {in_len:>10} {batch_size:>10} "
            f"{np.mean(latencies):>10.2f} ± {np.std(latencies):>4.2f} "
            f"{np.mean(tokens_per_sec):>10.2f} ± {np.std(tokens_per_sec):>4.2f}"
        )

    print("=" * 80 + "\n")


def write_results_json(results: list[IterationResult], output_path: str) -> None:
    """Write results to JSON file."""
    data = {
        "results": [asdict(r) for r in results],
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(output_path, "w") as f:
        json.dump(data, f, indent=2)
    logger.info("Results written to: %s", output_path)


def parse_comma_list(value: str) -> list[int]:
    """Parse comma-separated integers."""
    return [int(x.strip()) for x in value.split(",")]


def add_cli_args(parser: argparse.ArgumentParser) -> None:
    """Add CLI arguments for the iterations benchmark."""
    parser.add_argument(
        "--endpoints",
        type=str,
        required=True,
        help="Comma-separated list of endpoints (e.g., host1:8000,host2:8000)",
    )
    parser.add_argument(
        "--context-len",
        type=str,
        default="512",
        help="Context lengths, comma-separated for sweep (e.g., 512,1024,2048)",
    )
    parser.add_argument(
        "--input-len",
        type=str,
        default="128",
        help="Input lengths, comma-separated for sweep (e.g., 128,256)",
    )
    parser.add_argument(
        "--batch-size",
        type=str,
        default="1",
        help="Batch sizes, comma-separated for sweep (e.g., 1,4,8)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["prefill", "decode"],
        required=True,
        help="Benchmark mode: prefill or decode",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
        help="Number of iterations per parameter combination (default: 10)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable GPU profiling and download traces",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model name to use for requests",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for results",
    )


def main(args: argparse.Namespace | None = None):
    parser = argparse.ArgumentParser(
        description="Batch iteration benchmark for prefill/decode phases"
    )
    add_cli_args(parser)

    if args is None:
        args = parser.parse_args()

    config = BenchmarkConfig(
        endpoints=args.endpoints.split(","),
        context_lens=parse_comma_list(args.context_len),
        input_lens=parse_comma_list(args.input_len),
        batch_sizes=parse_comma_list(args.batch_size),
        mode=args.mode,
        iterations=args.iterations,
        profile=args.profile,
        model=args.model,
    )

    logger.info("Starting benchmark with config: %s", config)
    results = asyncio.run(run_benchmark(config))
    print_results_summary(results)

    if args.output:
        write_results_json(results, args.output)


if __name__ == "__main__":
    main()
