#!/usr/bin/env python3
"""Train the provided ``dehaze_net`` (Dehazing Network.py) on the O-HAZY data.

Example (folder layout as in the project folder):

    python train.py --data_root "/path/to/Dehazing Project Fall 2026" --out_dir runs/baseline

Pipeline
  * all training pairs are decoded once, down-scaled to --max_side and cached in RAM
  * training samples random --crop_size crops (random flips / 90-degree rotations)
  * --val_count pairs are held out of the training set for validation / model selection,
    so the test set is only touched by test.py
  * loss: L1 (optionally + --ssim_weight * (1 - SSIM)); optimiser: Adam + cosine LR decay
  * every epoch: last.pth is written; best.pth is the checkpoint with the best validation PSNR
  * history.json and loss_curves.png (train/val loss, val PSNR, val SSIM) are refreshed every epoch
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dehaze_data import FullImageDataset, PatchDataset, find_pairs, load_pairs, split_pairs
from dehaze_utils import (DehazeLoss, build_model, count_parameters, evaluate, find_network_file,
                          get_device, plot_history, seed_everything)


def parse_args():
    p = argparse.ArgumentParser(description="Train dehaze_net on O-HAZY.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--data_root", default=".", help="folder containing O-HAZY_train / O-HAZY_test / 'Dehazing Network.py'")
    g.add_argument("--train_dir", default=None, help="override: folder with hazy/ and GT/ (default <data_root>/O-HAZY_train)")
    g.add_argument("--net_file", default=None, help="path to 'Dehazing Network.py' (default: searched in data_root, script dir, cwd)")
    g.add_argument("--max_side", type=int, default=1024, help="down-scale images so the longer side is at most this (0 = full resolution)")
    g.add_argument("--crop_size", type=int, default=256, help="training crop size")
    g.add_argument("--crops_per_image", type=int, default=32, help="random crops drawn per training image per epoch")
    g.add_argument("--val_count", type=int, default=4, help="training pairs held out for validation (0 = no validation)")
    g = p.add_argument_group("model")
    g.add_argument("--gps", type=int, default=3, help="dehaze_net gps (number of feature groups fused)")
    g.add_argument("--dim", type=int, default=64, help="dehaze_net dim (feature channels)")
    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--batch_size", type=int, default=4)
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--lr_min", type=float, default=1e-6, help="final learning rate of the cosine schedule")
    g.add_argument("--weight_decay", type=float, default=0.0)
    g.add_argument("--ssim_weight", type=float, default=0.0, help="weight of the (1 - SSIM) loss term; 0 = plain L1")
    g = p.add_argument_group("run")
    g.add_argument("--out_dir", default="runs/baseline")
    g.add_argument("--val_every", type=int, default=1, help="validate every N epochs")
    g.add_argument("--num_workers", type=int, default=2)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--device", default="auto", help="auto | cuda | cpu")
    g.add_argument("--resume", default=None, help="checkpoint (e.g. runs/baseline/last.pth) to continue from; keep the same --epochs")
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = get_device(args.device)
    torch.backends.cudnn.benchmark = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    net_file = find_network_file(args.net_file, args.data_root)
    args.net_file = str(net_file)
    (out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[setup] device={device}  network={net_file}")

    # ---- data ---------------------------------------------------------------
    ckpt = torch.load(args.resume, map_location="cpu") if args.resume else None
    train_dir = Path(args.train_dir) if args.train_dir else Path(args.data_root) / "O-HAZY_train"
    pairs = find_pairs(train_dir)
    train_pairs, val_pairs = split_pairs(pairs, args.val_count, args.seed,
                                         val_ids=ckpt["split"]["val"] if ckpt else None)
    split = {"train": [p.id for p in train_pairs], "val": [p.id for p in val_pairs]}
    (out_dir / "split.json").write_text(json.dumps(split))
    print(f"[data] {len(train_pairs)} train pairs, {len(val_pairs)} validation pairs (ids {split['val']})")

    train_samples = load_pairs(train_pairs, args.max_side, "train images")
    train_set = PatchDataset(train_samples, args.crop_size, args.crops_per_image)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.num_workers, pin_memory=device.type == "cuda",
                              persistent_workers=args.num_workers > 0)
    val_loader = None
    if val_pairs:
        val_samples = load_pairs(val_pairs, args.max_side, "val images  ")
        val_loader = DataLoader(FullImageDataset(val_samples), batch_size=1, shuffle=False)

    # ---- model / optimiser --------------------------------------------------
    model_cfg = {"gps": args.gps, "dim": args.dim}
    model = build_model(net_file, **model_cfg).to(device)
    criterion = DehazeLoss(args.ssim_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr_min)
    print(f"[model] dehaze_net  params={count_parameters(model):,}  "
          f"iterations/epoch={len(train_loader)}  loss=L1" + (f" + {args.ssim_weight}*(1-SSIM)" if args.ssim_weight > 0 else ""))

    history, start_epoch, best_score, best_epoch = [], 0, -math.inf, 0
    if ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        history, start_epoch = ckpt["history"], ckpt["epoch"]
        best_score, best_epoch = ckpt["best_score"], ckpt["best_epoch"]
        print(f"[resume] continuing from epoch {start_epoch} (best so far: epoch {best_epoch})")

    # ---- training loop ------------------------------------------------------
    for epoch in range(start_epoch + 1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, seen = 0.0, 0
        for hazy, gt in train_loader:
            hazy, gt = hazy.to(device, non_blocking=True), gt.to(device, non_blocking=True)
            loss = criterion(model(hazy), gt)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss became {loss.item()} at epoch {epoch}; lower --lr and restart.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * hazy.size(0)
            seen += hazy.size(0)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        record = {"epoch": epoch, "lr": lr, "train_loss": loss_sum / seen,
                  "val_loss": None, "val_psnr": None, "val_ssim": None}
        if val_loader is not None and (epoch % args.val_every == 0 or epoch == args.epochs):
            val = evaluate(model, val_loader, device, criterion)
            record.update(val_loss=val["loss"], val_psnr=val["psnr"], val_ssim=val["ssim"])
        record["time_s"] = time.time() - t0
        history.append(record)

        # model selection: best validation PSNR (or lowest training loss without a validation set)
        score = record["val_psnr"] if val_loader is not None else -record["train_loss"]
        improved = score is not None and score > best_score
        if improved:
            best_score, best_epoch = score, epoch

        state = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "history": history, "best_score": best_score,
                 "best_epoch": best_epoch, "model_cfg": model_cfg, "args": vars(args), "split": split}
        torch.save(state, out_dir / "last.pth")
        if improved:
            torch.save(state, out_dir / "best.pth")
        (out_dir / "history.json").write_text(json.dumps(history, indent=2))
        plot_history(history, out_dir / "loss_curves.png")

        msg = f"epoch {epoch:03d}/{args.epochs} | lr {lr:.2e} | train {record['train_loss']:.4f}"
        if record["val_psnr"] is not None:
            msg += (f" | val {record['val_loss']:.4f} | PSNR {record['val_psnr']:.2f} dB"
                    f" | SSIM {record['val_ssim']:.4f}" + (" *" if improved else ""))
        print(msg + f" | {record['time_s']:.0f}s", flush=True)

    print(f"\n[done] best epoch {best_epoch}. Checkpoints, history.json and loss_curves.png are in {out_dir}/")
    print(f"       Evaluate on the test set with:\n"
          f"       python test.py --ckpt {out_dir / 'best.pth'} --data_root \"{args.data_root}\"")


if __name__ == "__main__":
    main()
