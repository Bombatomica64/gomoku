#!/usr/bin/env python3
"""Persistent GPU/CPU root-prior sidecar for Rust src/tf.rs (GTF1/GTR1 protocol).

Designed for low-latency single-board root inference on NVIDIA T500 (FP16 + optional
CUDA Graph) or any CUDA/CPU machine with zero CUDA build dependencies in Cargo.

Wire format (little-endian):
  Request  (376 bytes): b"GTF1" + cells[361 u8] + caps[2 u8] + pending[2 u8] + last1(u16) + last2(u16) + pad[3 u8]
  Response (1452 bytes): b"GTR1" + policy_probs[361 f32] + value_prob[f32]
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tf_v2 import CELLS, load_ckpt, make_gvec  # noqa: E402

REQ_HDR = b"GTF1"
RES_HDR = b"GTR1"
REQ_SIZE = 376


def read_exact(buf, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        c = buf.read(n - got)
        if not c:
            if got == 0:
                return b""
            raise EOFError("truncated GTF1 request")
        chunks.append(c)
        got += len(c)
    return b"".join(chunks)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", help="NetV2 .pt checkpoint from tf_v2.py")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--fp32", action="store_true", help="disable FP16 on CUDA")
    ap.add_argument("--cuda-graph", action="store_true", help="capture CUDA graph for minimum T500 latency")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    model, _ = load_ckpt(args.checkpoint, device)
    model.eval()
    use_fp16 = device.type == "cuda" and not args.fp32
    if use_fp16:
        model = model.half()

    # Static buffers (required if CUDA Graph is enabled, and avoids per-call allocs anyway)
    s_cells = torch.zeros((1, CELLS), dtype=torch.long, device=device)
    s_gvec = torch.zeros((1, 12), dtype=torch.float16 if use_fp16 else torch.float32, device=device)
    s_l1 = torch.full((1,), -1, dtype=torch.long, device=device)
    s_l2 = torch.full((1,), -1, dtype=torch.long, device=device)

    def run_once():
        pol, _, val, _ = model(s_cells, s_gvec, s_l1, s_l2)
        pol_f = pol.float().masked_fill(s_cells != 0, -1e9)
        probs = torch.softmax(pol_f, dim=-1)[0]
        vprob = torch.sigmoid(val.float())[0:1]
        return torch.cat([probs, vprob], dim=0)

    graph = None
    g_out = None
    with torch.inference_mode():
        if device.type == "cuda" and args.cuda_graph:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    _ = run_once()
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_out = run_once()
            torch.cuda.synchronize(device)
        else:
            _ = run_once()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    print(f"tf_server ready cfg={model.cfg} device={device} fp16={use_fp16} graph={graph is not None}", file=sys.stderr, flush=True)

    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    with torch.inference_mode():
        while True:
            raw = read_exact(stdin, REQ_SIZE)
            if not raw:
                break
            if raw[:4] != REQ_HDR:
                raise ValueError(f"bad GTF1 header: {raw[:4]!r}")
            cells_np = np.frombuffer(raw, dtype=np.uint8, count=CELLS, offset=4)
            own_c, opp_c, own_p, opp_p = raw[365], raw[366], raw[367], raw[368]
            l1, l2 = struct.unpack_from("<HH", raw, 369)

            s_cells[0].copy_(torch.from_numpy(cells_np.astype(np.int64)), non_blocking=True)
            g = torch.zeros((1, 12), dtype=torch.float32)
            g[0, min(own_c, 4)] = 1.0
            g[0, 5 + min(opp_c, 4)] = 1.0
            g[0, 10] = float(own_p)
            g[0, 11] = float(opp_p)
            s_gvec.copy_(g.to(dtype=s_gvec.dtype), non_blocking=True)
            s_l1[0] = l1 if l1 < CELLS else -1
            s_l2[0] = l2 if l2 < CELLS else -1

            if graph is not None:
                graph.replay()
                out_np = g_out.cpu().numpy().astype("<f4", copy=False)
            else:
                out_np = run_once().cpu().numpy().astype("<f4", copy=False)

            stdout.write(RES_HDR)
            stdout.write(out_np.tobytes())
            stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
