#!/usr/bin/env python3
"""Evaluate a trained dehaze_net checkpoint on the O-HAZY test set.

Example:

    python test.py --ckpt runs/baseline/best.pth --data_root "/path/to/Dehazing Project Fall 2026"

Outputs (in --out_dir, default <checkpoint folder>/test_results):
  metrics.csv          per-image PSNR / SSIM of the hazy input and of the dehazed output, inference time
  summary.json         mean PSNR / SSIM, parameter count, mean inference time, GPU memory
  dehazed/*.png        the network predictions
  comparisons/*.png    hazy | dehazed | ground truth for each image, plus comparison_grid.png with all of them

The images are pre-processed exactly as in training (same --max_side, read from the checkpoint),
and PSNR / SSIM are computed on that resolution with outputs clamped to [0, 1].
"""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from PIL import Image

from dehaze_data import find_pairs, load_pairs, to_tensor
from dehaze_utils import (build_model, count_parameters, find_network_file, get_device, psnr, ssim,
                          tensor_to_uint8)


def parse_args():
    p = argparse.ArgumentParser(description="Test a trained dehaze_net.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", required=True, help="checkpoint written by train.py (best.pth or last.pth)")
    p.add_argument("--data_root", default=".", help="folder containing O-HAZY_test / 'Dehazing Network.py'")
    p.add_argument("--test_dir", default=None, help="override: folder with hazy/ and GT/ (default <data_root>/O-HAZY_test)")
    p.add_argument("--net_file", default=None, help="path to 'Dehazing Network.py' (default: taken from the checkpoint, else searched)")
    p.add_argument("--max_side", type=int, default=None, help="override the image size used in training (default: same as training)")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    return p.parse_args()


def save_comparison(path, rows):
    """rows: list of (id, hazy_u8, pred_u8, gt_u8, metrics_text_for_hazy, metrics_text_for_pred)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rows), 3, figsize=(13, 3.6 * len(rows)), squeeze=False)
    for r, (img_id, hazy, pred, gt, m_hazy, m_pred) in enumerate(rows):
        for ax, img, title in zip(axes[r], (hazy, pred, gt),
                                  (f"Hazy input (#{img_id})\n{m_hazy}", f"Dehazed\n{m_pred}", "Ground truth")):
            ax.imshow(img)
            ax.set_title(title, fontsize=10)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    args = parse_args()
    device = get_device(args.device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    train_args = ckpt.get("args", {})
    net_file = args.net_file
    if net_file is None and train_args.get("net_file") and Path(train_args["net_file"]).is_file():
        net_file = train_args["net_file"]
    net_file = find_network_file(net_file, args.data_root)

    model = build_model(net_file, **ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    max_side = args.max_side if args.max_side is not None else train_args.get("max_side", 1024)
    print(f"[setup] device={device}  checkpoint epoch={ckpt['epoch']}  max_side={max_side}  "
          f"params={count_parameters(model):,}")

    test_dir = Path(args.test_dir) if args.test_dir else Path(args.data_root) / "O-HAZY_test"
    pairs = find_pairs(test_dir)
    samples = load_pairs(pairs, max_side, "test images")

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.ckpt).resolve().parent / "test_results"
    (out_dir / "dehazed").mkdir(parents=True, exist_ok=True)
    (out_dir / "comparisons").mkdir(parents=True, exist_ok=True)

    use_cuda = device.type == "cuda"
    if use_cuda:
        with torch.no_grad():                      # warm-up so timings exclude cuDNN set-up
            model(to_tensor(samples[0]["hazy"])[None].to(device))
        torch.cuda.reset_peak_memory_stats()

    records, figure_rows = [], []
    with torch.no_grad():
        for s in samples:
            hazy = to_tensor(s["hazy"])[None].to(device)
            gt = to_tensor(s["gt"])[None].to(device)
            if use_cuda:
                torch.cuda.synchronize()
            t0 = time.time()
            pred = model(hazy).clamp(0, 1)
            if use_cuda:
                torch.cuda.synchronize()
            dt = time.time() - t0

            rec = {"id": s["id"],
                   "psnr_input": psnr(hazy, gt).item(), "ssim_input": ssim(hazy, gt).item(),
                   "psnr": psnr(pred, gt).item(), "ssim": ssim(pred, gt).item(), "time_s": dt}
            records.append(rec)

            pred_u8 = tensor_to_uint8(pred[0])
            Image.fromarray(pred_u8).save(out_dir / "dehazed" / f"{s['id']:02d}_dehazed.png")
            row = (s["id"], s["hazy"], pred_u8, s["gt"],
                   f"PSNR {rec['psnr_input']:.2f} dB | SSIM {rec['ssim_input']:.3f}",
                   f"PSNR {rec['psnr']:.2f} dB | SSIM {rec['ssim']:.3f}")
            save_comparison(out_dir / "comparisons" / f"{s['id']:02d}_comparison.png", [row])
            figure_rows.append(row)
            print(f"  image {s['id']:02d}: input {rec['psnr_input']:.2f} dB / {rec['ssim_input']:.3f}"
                  f"  ->  output {rec['psnr']:.2f} dB / {rec['ssim']:.3f}   ({dt * 1000:.0f} ms)")
    save_comparison(out_dir / "comparison_grid.png", figure_rows)

    n = len(records)
    mean = lambda key: sum(r[key] for r in records) / n
    summary = {"checkpoint": str(args.ckpt), "epoch": ckpt["epoch"], "num_test_images": n, "max_side": max_side,
               "psnr": mean("psnr"), "ssim": mean("ssim"),
               "psnr_input": mean("psnr_input"), "ssim_input": mean("ssim_input"),
               "parameters": count_parameters(model), "mean_inference_time_s": mean("time_s"),
               "device": str(device),
               "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2 ** 20 if use_cuda else None}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(out_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    print(f"\n[test] {n} images | hazy input: PSNR {summary['psnr_input']:.2f} dB, SSIM {summary['ssim_input']:.4f}"
          f"\n       dehazed:     PSNR {summary['psnr']:.2f} dB, SSIM {summary['ssim']:.4f}"
          f"\n       results written to {out_dir}/")


if __name__ == "__main__":
    main()
