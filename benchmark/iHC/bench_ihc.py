# Copyright (C) 2026 Tencent.
"""Time iHC on fixed inputs. Use separate processes for different builds.

    python benchmark/iHC/bench_ihc.py --library /tmp/base.so --output base.json
    python benchmark/iHC/bench_ihc.py --library build/sm100/_C_sm100.abi3.so \
        --output new.json --baseline base.json

Use the same GPU and arguments for both runs. Repeat in reverse order to check
outliers. A slowdown over --limit percent on any case returns a nonzero status.
"""

import argparse
import gc
import json
from pathlib import Path
from statistics import geometric_mean, median

import torch


OPS = ("pre", "head", "post", "post_pre")
NORMS = ("off", "bf16", "fp32")
BATCHES = (1, 16, 48, 80, 128, 149, 297, 512, 1024, 4096, 8192, 8960)


def make_call(op, batch, hidden, norm):
    torch.cuda.manual_seed(13)
    fn = getattr(torch.ops.hpc, f"fuse_ihc_{op}")

    def rand(*shape):
        return torch.rand(shape, device="cuda", dtype=torch.float32)

    channels = rand(batch, 4, hidden).bfloat16()
    inputs = (channels,)
    if op in ("post", "post_pre"):
        inputs = (rand(batch, hidden).bfloat16(), channels, rand(batch, 4))
    if op != "post":
        groups = 1 if op == "head" else 2
        inputs += (
            rand(4 * groups, 4 * hidden).mul_(6e-3),
            rand(groups),
            rand(4 * groups),
            1e-5,
            1e-6,
        )
        if op != "head":
            inputs += (2.0,)
        rms_weight = None if norm == "off" else rand(hidden).bfloat16()
        inputs += (rms_weight, 1e-6, norm == "bf16")
    return lambda: fn(*inputs)


def measure(call, rounds, calls):
    # Capture multiple launches so short decode cases don't measure Python replay latency.
    for _ in range(5):
        call()
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin()
    try:
        for _ in range(calls):
            call()
    finally:
        graph.capture_end()
    for _ in range(3):
        graph.replay()

    events = [torch.cuda.Event(enable_timing=True) for _ in range(rounds + 1)]
    events[0].record()
    for event in events[1:]:
        graph.replay()
        event.record()
    events[-1].synchronize()
    graph.reset()
    return [a.elapsed_time(b) * 1000 / calls for a, b in zip(events, events[1:])]


def compare(results, baseline, limit):
    if baseline["device"] != results["device"] or baseline["settings"] != results["settings"]:
        raise ValueError("GPU, software or benchmark settings differ from baseline")
    old = baseline["samples_us"]
    new = results["samples_us"]
    if old.keys() != new.keys():
        raise ValueError("Case sets differ from baseline")
    ratios = {k: median(new[k]) / median(old[k]) for k in new}
    for op in results["settings"]["ops"]:
        group = [v for k, v in ratios.items() if k.split("/")[0] == op]
        print(f"{op:10} latency geomean {geometric_mean(group):.3f}x baseline")
    slow = sorted((k for k, v in ratios.items() if v > 1 + limit / 100), key=ratios.get)
    for key in reversed(slow):
        print(f"{key}: {median(old[key]):.3f} -> {median(new[key]):.3f} us ({ratios[key]:.3f}x)")
    print(f"{len(slow)}/{len(new)} cases slower by more than {limit:g}%")
    return bool(slow)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--ops", nargs="+", choices=OPS, default=list(OPS))
    parser.add_argument("--hidden", nargs="+", type=int, default=[3072, 4096, 6144])
    parser.add_argument("--batches", nargs="+", type=int, default=list(BATCHES))
    parser.add_argument("--norms", nargs="+", choices=NORMS, default=list(NORMS))
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--calls", type=int, default=64)
    parser.add_argument("--limit", type=float, default=5.0)
    args = parser.parse_args()
    if min(args.rounds, args.calls, *args.batches) < 1 or args.limit < 0:
        parser.error("Use positive rounds, calls and batches, and a nonnegative limit")
    if args.baseline and args.output.resolve() == args.baseline.resolve():
        parser.error("Choose a separate output file for the candidate")
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None

    torch.ops.load_library(str(args.library.resolve()))
    build = json.loads(torch.ops.hpc.built_json())
    props = torch.cuda.get_device_properties(0)
    if build["sm-arch"] != f"sm{props.major}{props.minor}":
        parser.error("Build architecture does not match visible GPU 0")
    results = {
        "device": [props.name, str(props.uuid), torch.__version__, torch.version.cuda],
        "build": build,
        "settings": {
            k: vars(args)[k] for k in ("ops", "hidden", "batches", "norms", "rounds", "calls")
        },
        "samples_us": {},
    }
    print(results["device"], build["git-hash"], flush=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for op in args.ops:
            for hidden in args.hidden:
                for batch in args.batches:
                    for norm in ["off"] if op == "post" else args.norms:
                        key = f"{op}/{hidden}/{batch}/{norm}"
                        call = make_call(op, batch, hidden, norm)
                        # Graph pools may keep every output alive until replay completes.
                        # Bound the captured output size, identically for both builds.
                        calls = min(args.calls, max(1, (512 << 20) // (batch * hidden * 12)))
                        samples = measure(call, args.rounds, calls)
                        results["samples_us"][key] = samples
                        print(f"{key:28} {median(samples):8.3f} us", flush=True)
                        del call
                        if batch >= 1024:
                            gc.collect()
                            torch.cuda.empty_cache()
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    return compare(results, baseline, args.limit) if baseline else False


if __name__ == "__main__":
    raise SystemExit(main())
