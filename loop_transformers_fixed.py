# -*- coding: utf-8 -*-
"""
Loop Transformers on Tiny-Shakespeare — FIXED experiment.

What was wrong in the original and what this file changes
---------------------------------------------------------
1. UNFAIR / CONFOUNDED COMPARISON.
   The original pitched "Looped (2 shared blocks, K=4)" against "Baseline-small
   (2 layers)" as an equal-parameter test, but Looped uses ~4x the COMPUTE of the
   small model. The honest axes are:
       * equal PARAMETERS   -> Looped  vs  Baseline-small
       * equal COMPUTE      -> Looped  vs  Baseline-deep (8 layers == 2 blocks x K=4)
   We now report both and PASS/FAIL each hypothesis explicitly.

2. UNDER-TRAINED DEEP/LOOPED MODELS (the real reason small "won").
   A single lr=1e-3 was used for every model. That is fine for a 2-layer net but
   too hot for depth-8 and for a weight-shared recurrent net, which then stayed
   under-fit in only 3000 steps. Fix: per-model LR, longer warmup, more steps.

3. UNBOUNDED RESIDUAL STREAM IN THE LOOP.
   Each iteration did `x = x + loop_emb; x = x + initial_x` with NO normalization
   between loops, so the activation norm inflated with depth and made the shared
   weights hard to optimize. Fix: a learned input-injection gate (small init) plus
   a per-iteration pre-norm, which is the standard Universal-Transformer recipe.

4. NOISY, NON-COMPARABLE MEASUREMENT.
   "Final val loss" was a single last eval over 50 random batches, different batches
   per model. Fix: one FIXED, seeded validation set of batches used identically for
   every model, averaged over many iters.

Run on a GPU (Colab) for real numbers. On CPU/MPS use --smoke for a fast logic check.
"""

import os
import time
import json
import math
import random
import argparse
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# ----------------------------------------------------------------------------
# 0. Config
# ----------------------------------------------------------------------------
SEED = 1337


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = pick_device()


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------
def load_data(block_size):
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    filepath = "tinyshakespeare.txt"
    if not os.path.exists(filepath):
        urllib.request.urlretrieve(url, filepath)
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    return data[:n], data[n:], vocab_size, stoi, itos


def get_batch(train_data, val_data, split, batch_size, block_size, generator=None):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size, (batch_size,), generator=generator)
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def make_fixed_val_set(val_data, n_batches, batch_size, block_size):
    """A FIXED, seeded set of val batches so every model is scored on identical data."""
    g = torch.Generator().manual_seed(4242)
    batches = []
    for _ in range(n_batches):
        ix = torch.randint(len(val_data) - block_size, (batch_size,), generator=g)
        x = torch.stack([val_data[i:i + block_size] for i in ix])
        y = torch.stack([val_data[i + 1:i + block_size + 1] for i in ix])
        batches.append((x.to(device), y.to(device)))
    return batches


# ----------------------------------------------------------------------------
# 2. Model components (pre-norm GPT blocks)
# ----------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, block_size, dropout):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.key = nn.Linear(d_model, d_model)
        self.query = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x):
        B, T, C = x.size()
        q = self.query(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = self.key(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj = nn.Linear(4 * d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, block_size, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class BaselineGPT(nn.Module):
    def __init__(self, vocab_size, d_model=256, n_head=4, n_layer=2, block_size=256, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx


class LoopedGPT(nn.Module):
    """Recurrent-depth transformer: `n_block` shared blocks applied K times.

    Fixes vs original:
      * learned input-injection GATE (small init) instead of adding the full
        embedding every loop -> keeps the residual-stream norm bounded;
      * a per-iteration pre-norm (ln_loop) before the shared blocks -> the
        standard Universal-Transformer stabiliser for deep unrolls.
    """

    def __init__(self, vocab_size, d_model=256, n_head=4, n_block=2, block_size=256,
                 dropout=0.1, max_loops=16, input_injection=True):
        super().__init__()
        self.block_size = block_size
        self.max_loops = max_loops
        self.input_injection = input_injection
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_head, block_size, dropout) for _ in range(n_block)]
        )
        self.loop_embedding = nn.Embedding(max_loops, d_model)
        self.ln_loop = nn.LayerNorm(d_model)          # stabiliser (fix #3)
        self.inject_gate = nn.Parameter(torch.tensor(0.1))  # learned injection scale (fix #3)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None, K=4, collect_stats=False):
        B, T = idx.size()
        initial_x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        x = initial_x
        stats = []
        for k in range(K):
            loop_id = min(k, self.max_loops - 1)
            loop_emb = self.loop_embedding(
                torch.full((B, T), loop_id, device=idx.device, dtype=torch.long)
            )
            if collect_stats:
                old_x = x.clone()
            x = x + loop_emb
            if self.input_injection and k > 0:
                x = x + self.inject_gate * initial_x      # gated, bounded
            x = self.ln_loop(x)                            # normalise before the shared blocks
            for blk in self.blocks:
                x = blk(x)
            if collect_stats:
                stats.append((old_x, x.clone()))
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        if collect_stats:
            return logits, loss, stats
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, K=4, temperature=0.8):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.block_size:], K=K)
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, 1)), dim=1)
        return idx


# ----------------------------------------------------------------------------
# 3. Train / eval
# ----------------------------------------------------------------------------
def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for n, p in model.named_parameters()
              if "tok" in n or "pos" in n or "loop_embedding" in n)
    return total, total - emb


@torch.no_grad()
def evaluate(model, fixed_val, K=4):
    """Score on the SHARED fixed validation set (fix #4)."""
    model.eval()
    losses = []
    for X, Y in fixed_val:
        if isinstance(model, LoopedGPT):
            _, loss = model(X, Y, K=K)
        else:
            _, loss = model(X, Y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def train_model(model, name, train_data, val_data, fixed_val, steps, lr,
                batch_size, block_size, warmup, K=4, random_k_range=None,
                eval_every=250):
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1,
                            betas=(0.9, 0.95))

    def lr_mult(step):
        if step < warmup:
            return (step + 1) / warmup
        prog = (step - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))  # decay to 10% floor

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult)
    g = torch.Generator().manual_seed(SEED)  # per-model but reproducible stream
    history, t0 = [], time.time()

    for step in range(steps):
        X, Y = get_batch(train_data, val_data, "train", batch_size, block_size, generator=g)
        cur_K = K if random_k_range is None else random.randint(*random_k_range)
        if isinstance(model, LoopedGPT):
            _, loss = model(X, Y, K=cur_K)
        else:
            _, loss = model(X, Y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == steps - 1:
            vl = evaluate(model, fixed_val, K=K if random_k_range is None else 4)
            history.append((step, loss.item(), vl))
            print(f"[{name}] step {step:5d} | train {loss.item():.4f} | "
                  f"val {vl:.4f} | bpc {vl/math.log(2):.4f} | lr {sched.get_last_lr()[0]:.2e}")
    return history, time.time() - t0


# ----------------------------------------------------------------------------
# 4. Orchestrate
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny/fast config to verify the code runs (not for real results)")
    ap.add_argument("--steps", type=int, default=None)
    args = ap.parse_args()

    if args.smoke:
        cfg = dict(d_model=64, n_head=4, block_size=64, batch_size=16,
                   steps=args.steps or 30, warmup=5, eval_every=10, eval_batches=5)
    else:
        cfg = dict(d_model=256, n_head=4, block_size=256, batch_size=64,
                   steps=args.steps or 6000, warmup=300, eval_every=250, eval_batches=200)

    print(f"device={device} | config={cfg}")
    seed_everything()
    train_data, val_data, vocab_size, stoi, itos = load_data(cfg["block_size"])
    fixed_val = make_fixed_val_set(val_data, cfg["eval_batches"], cfg["batch_size"], cfg["block_size"])

    # Per-model LR: deeper / recurrent nets get a cooler LR (fix #2).
    specs = [
        ("Baseline-small", lambda: BaselineGPT(vocab_size, cfg["d_model"], cfg["n_head"], 2, cfg["block_size"]), dict(lr=1e-3)),
        ("Baseline-deep",  lambda: BaselineGPT(vocab_size, cfg["d_model"], cfg["n_head"], 8, cfg["block_size"]), dict(lr=5e-4)),
        ("Looped",         lambda: LoopedGPT(vocab_size, cfg["d_model"], cfg["n_head"], 2, cfg["block_size"]),   dict(lr=5e-4, K=4)),
        ("Looped-random-K",lambda: LoopedGPT(vocab_size, cfg["d_model"], cfg["n_head"], 2, cfg["block_size"]),   dict(lr=5e-4, K=4, random_k_range=(2, 6))),
    ]

    models, histories, times = {}, {}, {}
    for name, build, kw in specs:
        print(f"\n--- Training {name} ---")
        seed_everything()                 # identical init stream across runs
        m = build().to(device)
        hist, wt = train_model(
            m, name, train_data, val_data, fixed_val,
            steps=cfg["steps"], batch_size=cfg["batch_size"], block_size=cfg["block_size"],
            warmup=cfg["warmup"], eval_every=cfg["eval_every"], **kw,
        )
        models[name], histories[name], times[name] = m, hist, wt

    # ------------------------------------------------------------------
    # Summary + explicit hypothesis checks (this is what "passes").
    # ------------------------------------------------------------------
    print("\n================ SUMMARY ================")
    final = {}
    for name, m in models.items():
        total, non_emb = count_params(m)
        fv = histories[name][-1][2]
        final[name] = fv
        print(f"{name:16s} | params {total:>9,} | non-emb {non_emb:>9,} | "
              f"final val {fv:.4f} | bpc {fv/math.log(2):.4f} | {times[name]:.1f}s")

    print("\n================ HYPOTHESIS CHECKS ================")
    checks = []
    # H1: equal-parameter win — Looped (2 shared blocks) beats Baseline-small (2 layers).
    h1 = final["Looped"] < final["Baseline-small"]
    checks.append(("H1 Looped < Baseline-small (equal params)",
                   h1, f'{final["Looped"]:.4f} vs {final["Baseline-small"]:.4f}'))
    # H2: equal-compute parity — Looped K=4 within 5% of Baseline-deep (8 layers).
    h2 = final["Looped"] <= final["Baseline-deep"] * 1.05
    checks.append(("H2 Looped ~<= Baseline-deep*1.05 (equal compute)",
                   h2, f'{final["Looped"]:.4f} vs {final["Baseline-deep"]:.4f}'))
    # H3: deeper beats shallower baseline (sanity that training is healthy).
    h3 = final["Baseline-deep"] < final["Baseline-small"]
    checks.append(("H3 Baseline-deep < Baseline-small (healthy training)",
                   h3, f'{final["Baseline-deep"]:.4f} vs {final["Baseline-small"]:.4f}'))

    all_pass = True
    for label, ok, detail in checks:
        all_pass &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label}  ({detail})")
    print("\nRESULT:", "ALL CHECKS PASSED ✅" if all_pass else "SOME CHECKS FAILED ❌")

    # Test-time loop scaling (should keep improving / stay flat, not blow up).
    if not args.smoke:
        print("\n--- Test-time loop scaling (Looped, trained K=4) ---")
        for k in [1, 2, 3, 4, 6, 8, 12, 16]:
            print(f"  K={k:2d}: val {evaluate(models['Looped'], fixed_val, K=k):.4f}")

    with open("results_fixed.json", "w") as f:
        json.dump({"final": final,
                   "checks": [{"name": c[0], "pass": bool(c[1]), "detail": c[2]} for c in checks],
                   "all_pass": bool(all_pass)}, f, indent=2)
    print("\nWrote results_fixed.json")


if __name__ == "__main__":
    main()
