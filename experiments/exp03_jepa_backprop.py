"""Stage-3 sanity: SNN front-end + JEPA core, trained with vanilla backprop.

This script answers a single question: can the embedding-prediction
objective even learn modular arithmetic? If yes, we know the architecture
is sound and any failure of the FF version is FF's fault, not JEPA's.

Eval is a nearest-neighbour lookup over the p possible target embeddings:
for each (a, b, =), the predictor outputs an embedding; we declare the
predicted answer to be the c whose target embedding is closest in cosine
similarity. Accuracy = how often that matches the true c.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import JEPAConfig, SNNConfig, default
from src.data import make_loaders, vocab_size
from src.jepa_core import JEPACore, vicreg_loss
from src.telemetry import CsvLogger, fmt_metrics


def all_target_embeddings(model: JEPACore, p: int, device: str) -> torch.Tensor:
    """[p, D] target embeddings for c = 0..p-1."""
    cs = torch.arange(p, device=device).unsqueeze(1)   # [p, 1]
    with torch.no_grad():
        return model.target_encoder(cs)                # [p, D]


@torch.no_grad()
def evaluate(model: JEPACore, loader, p: int, device: str):
    model.eval()
    bank = all_target_embeddings(model, p, device)
    bank_n = F.normalize(bank, dim=-1)
    correct = total = 0
    mse_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        ctx = model.context_encoder(x)
        pred = model.predictor(ctx)
        pred_n = F.normalize(pred, dim=-1)
        sim = pred_n @ bank_n.T                         # [B, p]
        guess = sim.argmax(dim=-1)
        correct += (guess == y).sum().item()
        total += y.numel()
        # also report the MSE to the *true* target embedding
        true_emb = bank[y]
        mse_sum += F.mse_loss(pred, true_emb, reduction="sum").item()
    return correct / total, mse_sum / (total * bank.shape[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", type=str, default="runs/exp03_jepa_bp")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--contrastive-w", type=float, default=1.0,
                    help="weight on cross-entropy-over-bank loss (set 0 to disable)")
    ap.add_argument("--mse-w", type=float, default=1.0,
                    help="weight on direct MSE(pred, true_target) loss")
    ap.add_argument("--temp", type=float, default=0.1,
                    help="softmax temperature for contrastive loss")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = default()

    train_loader, val_loader = make_loaders(
        args.p, args.train_frac, args.batch_size, args.seed
    )
    model = JEPACore(
        vocab_size=vocab_size(args.p),
        snn_cfg=cfg.snn,
        jepa_cfg=cfg.jepa,
    ).to(args.device)

    opt = torch.optim.AdamW(
        list(model.context_encoder.parameters()) + list(model.predictor.parameters()),
        lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98),
    )

    logger = CsvLogger(args.log_dir, "train")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,} | device: {args.device} | "
          f"train: {len(train_loader.dataset)} | val: {len(val_loader.dataset)}")

    for epoch in range(args.epochs):
        model.train()
        train_mse_sum = 0.0
        train_vic_sum = 0.0
        train_correct = train_total = 0

        for x, y in train_loader:
            x = x.to(args.device)
            y_dev = y.to(args.device)
            y_tok = y_dev.unsqueeze(1)                     # [B, 1] target token
            pred, tgt, ctx = model(x, y_tok)
            mse = F.mse_loss(pred, tgt)
            vic = vicreg_loss(ctx, cfg.jepa.vicreg_var_w, cfg.jepa.vicreg_cov_w)
            loss = args.mse_w * mse + vic
            if args.contrastive_w > 0:
                with torch.no_grad():
                    bank = all_target_embeddings(model, args.p, args.device)
                    bank_n = F.normalize(bank, dim=-1)
                pred_n = F.normalize(pred, dim=-1)
                logits = (pred_n @ bank_n.T) / args.temp   # [B, p]
                ce = F.cross_entropy(logits, y_dev)
                loss = loss + args.contrastive_w * ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.update_target_ema()

            train_mse_sum += mse.item() * y.numel()
            train_vic_sum += vic.item() * y.numel()
            train_total += y.numel()
            # cheap train acc via NN lookup over current bank
            with torch.no_grad():
                bank = all_target_embeddings(model, args.p, args.device)
                guess = (F.normalize(pred, dim=-1) @ F.normalize(bank, dim=-1).T).argmax(-1)
                train_correct += (guess == y.to(args.device)).sum().item()

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            train_acc = train_correct / train_total
            val_acc, val_mse = evaluate(model, val_loader, args.p, args.device)
            metrics = dict(
                epoch=epoch,
                train_mse=train_mse_sum / train_total,
                train_vic=train_vic_sum / train_total,
                train_acc=train_acc,
                val_mse=val_mse,
                val_acc=val_acc,
            )
            logger.log(**metrics)
            print(fmt_metrics(metrics))

    logger.close()


if __name__ == "__main__":
    main()
