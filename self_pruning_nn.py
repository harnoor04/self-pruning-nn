"""
Self-Pruning Neural Network for CIFAR-10 Classification
=======================================================
Implements a feed-forward network with learnable gate parameters
that encourage weight sparsity via L1 regularization during training.

Author: AI Engineering Candidate
Task  : Tredence Analytics – AI Engineer Intern Case Study

Root-cause fixes in this version (v3):
  1. gate_scores initialised at +4.0 (sigmoid(4)~0.98) so all gates START near 1.
     This is the critical fix: gates must begin OPEN so the L1 penalty has something
     to close. If they start at 0.5 (score=0) the L1 and task gradients balance out
     from epoch 1 and gates never polarise toward 0 or 1.
  2. gate_scores use a HIGHER learning rate (10x) than weights via param groups.
     Gates need to move faster because they are driven by both the task-loss
     gradient AND a constant +lambda L1 gradient simultaneously.
  3. Sparsity loss is NORMALISED by total number of gates so lambda is
     scale-independent and interpretable regardless of network size.
  4. Lambda values adjusted to [1.0, 5.0, 20.0] to match the normalised loss scale.
  5. gate_scores excluded from weight_decay (no competing L2+L1 on same param).
  6. Gates cached in forward() to avoid double sigmoid per batch.
  7. Gradient flow verification included.
  8. Consistent sp_loss accumulation and logging.
"""

import math
import random
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader


# ─────────────────────────────────────────────
# 0.  Reproducibility
# ─────────────────────────────────────────────

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Pin all random sources for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────
# 1.  PrunableLinear Layer
# ─────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    A drop-in replacement for nn.Linear that adds a learnable gate for
    every weight scalar.

    Forward pass:
        gates         = sigmoid(gate_scores)         values in (0, 1)
        pruned_weight = weight * gates               element-wise multiply
        output        = x @ pruned_weight.T + bias

    INITIALISATION RATIONALE (critical):
        gate_scores are initialised at +4.0 so sigmoid(4.0) = 0.982.
        All gates begin nearly OPEN (close to 1). The L1 penalty then
        gradually CLOSES gates that are not needed. If scores start at 0
        (gates at 0.5), the L1 gradient and task gradient compete from
        epoch 1 and gates never reach exactly 0 -- producing the flat
        0.0% sparsity bug seen in the previous version.

    Gates are cached as self._gates after forward() so sparsity_loss()
    reuses them without recomputing sigmoid -- no efficiency loss.

    Gradients flow automatically through all differentiable ops:
        d(loss)/d(gate_scores) via sigmoid derivative + L1 constant grad.
        d(loss)/d(weight)      via pruned_weight element-wise product.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features

        # Standard weight and optional bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

        # Gate scores: initialised at +4.0 => sigmoid(4.0) ~ 0.982 (gates OPEN)
        # The L1 sparsity penalty will push unneeded scores toward -inf (gate->0).
        # Useful connections resist because their task-gradient keeps scores positive.
        self.gate_scores = nn.Parameter(
            torch.full((out_features, in_features), fill_value=4.0)
        )

        # Cache filled by forward(); read by sparsity_loss() to avoid double sigmoid.
        self._gates: Optional[torch.Tensor] = None

        # Kaiming He initialisation for weights
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)   # (out, in) in (0,1)
        self._gates   = gates                              # cache for sparsity_loss
        pruned_weight = self.weight * gates
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Detached gate values on CPU for analysis / plotting."""
        return torch.sigmoid(self.gate_scores).detach().cpu()

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, "
                f"out_features={self.out_features}, "
                f"bias={self.bias is not None}")


# ─────────────────────────────────────────────
# 2.  Network Architecture
# ─────────────────────────────────────────────

class SelfPruningNet(nn.Module):
    """
    Four-layer feed-forward network with PrunableLinear layers.

    Architecture (CIFAR-10 -> 10 classes):
        Input  : 32x32x3 = 3072
        FC1    : 3072 -> 1024  + BatchNorm + ReLU + Dropout(0.3)
        FC2    : 1024 ->  512  + BatchNorm + ReLU + Dropout(0.3)
        FC3    :  512 ->  256  + BatchNorm + ReLU + Dropout(0.3)
        Output :  256 ->   10  (raw logits)

    Total learnable parameters ~4.8 M (weights + biases + gate_scores).
    MLP ceiling on CIFAR-10 is ~55-60%; a CNN would reach ~80%+.
    Architecture is feed-forward as specified in the task.
    """

    def __init__(self, dropout_p: float = 0.3) -> None:
        super().__init__()
        self.fc1 = PrunableLinear(3072, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.fc2 = PrunableLinear(1024, 512)
        self.bn2 = nn.BatchNorm1d(512)
        self.fc3 = PrunableLinear(512, 256)
        self.bn3 = nn.BatchNorm1d(256)
        self.fc4 = PrunableLinear(256, 10)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.bn1(self.fc1(x))))
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        x = self.dropout(F.relu(self.bn3(self.fc3(x))))
        return self.fc4(x)

    def prunable_layers(self) -> List[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def total_gates(self) -> int:
        return sum(l.gate_scores.numel() for l in self.prunable_layers())


# ─────────────────────────────────────────────
# 3.  Loss & Sparsity Utilities
# ─────────────────────────────────────────────

def sparsity_loss(model: SelfPruningNet) -> torch.Tensor:
    """
    NORMALISED L1 norm of all gate values.

    Dividing by total gate count makes lambda scale-independent:
    the same lambda produces similar sparsity regardless of network size.
    Without normalisation a wider network needs a proportionally smaller
    lambda to achieve the same sparsity -- making hyperparameter tuning
    network-size-dependent and error-prone.

    Reads layer._gates cached during forward() -- no extra sigmoid.
    """
    parts   = []
    total_n = 0
    for layer in model.prunable_layers():
        g = layer._gates if layer._gates is not None else torch.sigmoid(layer.gate_scores)
        parts.append(g.sum())
        total_n += g.numel()
    return sum(parts) / max(total_n, 1)


def total_loss(
    logits:  torch.Tensor,
    targets: torch.Tensor,
    model:   SelfPruningNet,
    lam:     float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Total Loss = CrossEntropyLoss + lambda * SparsityLoss

    Returns (total, ce_loss, raw_sp_loss).
    sp_loss is returned unscaled so CE and SP can be logged independently.
    """
    ce  = F.cross_entropy(logits, targets)
    sp  = sparsity_loss(model)
    tot = ce + lam * sp
    return tot, ce, sp


def compute_sparsity(model: SelfPruningNet, threshold: float = 1e-2) -> float:
    """Percentage of gates below threshold (treated as pruned)."""
    gates  = collect_gate_values(model)
    pruned = (gates < threshold).sum().item()
    return 100.0 * pruned / gates.numel()


def collect_gate_values(model: SelfPruningNet) -> torch.Tensor:
    """All gate values from every PrunableLinear flattened into one 1-D tensor."""
    return torch.cat([l.get_gates().flatten() for l in model.prunable_layers()])


# ─────────────────────────────────────────────
# 3b. Inference-Time Pruning
# ─────────────────────────────────────────────

def apply_inference_pruning(model: SelfPruningNet, threshold: float = 1e-2) -> None:
    """
    Hard-zero all weights whose corresponding gate value is below `threshold`.

    During training the gates soft-suppress weights (multiply by a small value
    near 0). At inference time it is more efficient to make those weights
    *exactly* zero so that:
        - Sparse matrix libraries can skip the multiplications entirely.
        - The effective parameter count can be measured precisely.
        - Results are deterministic (no floating-point near-zero residuals).

    This operation is performed IN-PLACE and is NOT differentiable.
    Call it only after training is complete, before evaluation or deployment.

    Args:
        model     : Trained SelfPruningNet.
        threshold : Gates below this value are treated as pruned (default 1e-2).
    """
    with torch.no_grad():
        for layer in model.prunable_layers():
            gates = torch.sigmoid(layer.gate_scores)
            mask  = (gates >= threshold).float()          # 1 where kept, 0 where pruned
            layer.weight.mul_(mask)                        # zero out pruned weights in-place
            # Optionally also zero the gate_scores for fully dead gates so that
            # future sigmoid calls also return 0 (makes the zeroing persistent).
            layer.gate_scores.data[gates < threshold] = -100.0  # sigmoid(-100) ~ 0


def count_effective_parameters(
    model:     SelfPruningNet,
    threshold: float = 1e-2,
) -> Dict:
    """
    Count parameters before and after inference-time pruning.

    Returns a dict with:
        total_params        : All learnable scalars (weights + biases + gate_scores).
        weight_params       : Only weight + bias params (no gate_scores).
        active_weights      : Weight params whose gate > threshold.
        pruned_weights      : Weight params whose gate <= threshold.
        size_reduction_pct  : Percentage of weight params removed by pruning.

    Why separate weight_params from total_params?
        gate_scores are bookkeeping tensors — they do not contribute to the
        model's forward-pass computation after inference pruning is applied.
        Comparing weight_params vs active_weights gives the true "model size
        reduction" that matters for deployment.
    """
    total_params   = sum(p.numel() for p in model.parameters())
    weight_params  = sum(
        p.numel() for n, p in model.named_parameters()
        if "gate_scores" not in n
    )

    pruned_count = 0
    for layer in model.prunable_layers():
        gates        = torch.sigmoid(layer.gate_scores)
        pruned_count += (gates < threshold).sum().item()
        # bias is never gated, so only weight rows are counted here

    active_weights     = weight_params - pruned_count
    size_reduction_pct = 100.0 * pruned_count / max(weight_params, 1)

    return {
        "total_params":       total_params,
        "weight_params":      weight_params,
        "active_weights":     active_weights,
        "pruned_weights":     pruned_count,
        "size_reduction_pct": size_reduction_pct,
    }


# ─────────────────────────────────────────────
# 3c. Baseline (Unpruned) Model
# ─────────────────────────────────────────────

class BaselineNet(nn.Module):
    """
    Identical architecture to SelfPruningNet but uses standard nn.Linear layers.

    Purpose: establish a baseline accuracy with the same capacity and
    hyperparameters so that the accuracy cost of pruning can be measured.

    Why is this a fair baseline?
        - Same layer sizes (3072→1024→512→256→10).
        - Same BatchNorm, ReLU, Dropout settings.
        - Trained with identical lr, epochs, and seed.
        - Only difference: no gate_scores, no sparsity loss (lambda=0).
    """

    def __init__(self, dropout_p: float = 0.3) -> None:
        super().__init__()
        self.fc1     = nn.Linear(3072, 1024)
        self.bn1     = nn.BatchNorm1d(1024)
        self.fc2     = nn.Linear(1024, 512)
        self.bn2     = nn.BatchNorm1d(512)
        self.fc3     = nn.Linear(512, 256)
        self.bn3     = nn.BatchNorm1d(256)
        self.fc4     = nn.Linear(256, 10)
        self.dropout = nn.Dropout(p=dropout_p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.bn1(self.fc1(x))))
        x = self.dropout(F.relu(self.bn2(self.fc2(x))))
        x = self.dropout(F.relu(self.bn3(self.fc3(x))))
        return self.fc4(x)


def run_baseline(
    train_loader: DataLoader,
    val_loader:   DataLoader,
    test_loader:  DataLoader,
    device:       torch.device,
    epochs:       int   = 30,
    lr:           float = 1e-3,
    patience:     int   = 7,
) -> Dict:
    """Train and evaluate the baseline (no-pruning) model."""
    print(f"\n{'='*62}")
    print(f"  Baseline  (no pruning, lambda = 0)")
    print(f"{'='*62}")

    set_seed(SEED)
    model     = BaselineNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc   = 0.0
    best_state     = None
    patience_count = 0

    for epoch in range(1, epochs + 1):
        model.train()
        ce_sum = 0.0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            ce         = F.cross_entropy(model(imgs), lbls)
            ce.backward()
            optimizer.step()
            ce_sum += ce.item() * imgs.size(0)

        val_acc = evaluate(model, val_loader, device)
        scheduler.step()

        print(f"  Ep {epoch:02d}/{epochs} | CE {ce_sum/len(train_loader.dataset):.4f} | "
              f"Val {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"  Early stop at epoch {epoch}.")
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_acc   = evaluate(model, test_loader, device)
    num_params = sum(p.numel() for n, p in model.named_parameters())

    print(f"\n  * Baseline Test Accuracy : {test_acc:.2f}%")
    print(f"  * Baseline Parameters    : {num_params:,}")
    return {"test_acc": test_acc, "num_params": num_params}


# ─────────────────────────────────────────────
# 4.  Gradient Flow Verification
# ─────────────────────────────────────────────

def verify_gradient_flow(
    model:  SelfPruningNet,
    loader: DataLoader,
    device: torch.device,
    lam:    float = 5.0,
) -> None:
    """
    One forward + backward pass to confirm every parameter -- including
    gate_scores -- receives a non-zero gradient.  Validates the autograd chain:
        sigmoid(gate_scores) -> pruned_weight -> F.linear -> loss
    """
    model.train()
    imgs, lbls = next(iter(loader))
    imgs, lbls = imgs.to(device), lbls.to(device)

    logits     = model(imgs)
    loss, _, _ = total_loss(logits, lbls, model, lam)
    loss.backward()

    print("\n  Gradient Flow Verification")
    print("  " + "-" * 52)
    all_ok = True
    for name, param in model.named_parameters():
        ok     = param.grad is not None and param.grad.abs().sum().item() > 0
        status = "OK     " if ok else "MISSING"
        if not ok:
            all_ok = False
        print(f"    {status}  {name}")
    print(f"  => {'All parameters receive gradients. Chain intact.' if all_ok else 'WARNING: missing gradients!'}\n")
    model.zero_grad()


# ─────────────────────────────────────────────
# 5.  Data Loading
# ─────────────────────────────────────────────

def get_cifar10_loaders(
    batch_size:   int   = 256,
    val_fraction: float = 0.1,
    num_workers:  int   = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Load full training set twice: once with train transforms, once with test transforms.
    # val_ds must use test_tf (no random augmentation) for unbiased validation accuracy.
    full_train = torchvision.datasets.CIFAR10(root="./data", train=True,
                                               download=True, transform=train_tf)
    full_val   = torchvision.datasets.CIFAR10(root="./data", train=True,
                                               download=True, transform=test_tf)
    val_n = int(len(full_train) * val_fraction)
    trn_n = len(full_train) - val_n
    indices     = torch.randperm(len(full_train),
                                  generator=torch.Generator().manual_seed(SEED)).tolist()
    trn_idx, val_idx = indices[:trn_n], indices[trn_n:]
    trn_ds = torch.utils.data.Subset(full_train, trn_idx)
    val_ds = torch.utils.data.Subset(full_val,   val_idx)
    tst_ds = torchvision.datasets.CIFAR10(root="./data", train=False,
                                           download=True, transform=test_tf)

    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
    return (DataLoader(trn_ds, shuffle=True,  **kw),
            DataLoader(val_ds, shuffle=False, **kw),
            DataLoader(tst_ds, shuffle=False, **kw))


# ─────────────────────────────────────────────
# 6.  Optimiser Factory
# ─────────────────────────────────────────────

def make_optimizer(
    model:              SelfPruningNet,
    lr:                 float = 1e-3,
    gate_lr_multiplier: float = 10.0,
) -> torch.optim.Optimizer:
    """
    Adam with two parameter groups:

        weights / biases -> lr=lr,              weight_decay=1e-4
        gate_scores      -> lr=lr*10,           weight_decay=0.0

    Why higher lr for gates?
        Gates are pushed by the task-loss gradient (variable) AND the
        constant +lambda L1 gradient every step. A 10x lr lets the L1
        signal accumulate quickly enough to drive gates below the 0.01
        threshold within 30 epochs.

    Why weight_decay=0.0 for gates?
        weight_decay applies L2 regularisation. L2 + L1 on the same
        parameter creates competing forces that dilute the sparsity
        signal. Gates are already regularised by the L1 term.
    """
    gate_params  = [p for n, p in model.named_parameters() if "gate_scores" in n]
    other_params = [p for n, p in model.named_parameters() if "gate_scores" not in n]

    return torch.optim.Adam([
        {"params": other_params, "lr": lr,                    "weight_decay": 1e-4},
        {"params": gate_params,  "lr": lr * gate_lr_multiplier, "weight_decay": 0.0},
    ])


# ─────────────────────────────────────────────
# 7.  Training & Evaluation
# ─────────────────────────────────────────────

def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            correct   += (model(imgs).argmax(1) == lbls).sum().item()
            total     += lbls.size(0)
    return 100.0 * correct / total


def train_one_epoch(
    model:     SelfPruningNet,
    loader:    DataLoader,
    optimizer: torch.optim.Optimizer,
    lam:       float,
    device:    torch.device,
) -> Tuple[float, float, float]:
    """Returns (avg_total, avg_ce, avg_raw_sp).  sp is raw/unscaled."""
    model.train()
    tot_s = ce_s = sp_s = 0.0

    for imgs, lbls in loader:
        imgs, lbls    = imgs.to(device), lbls.to(device)
        optimizer.zero_grad()
        logits        = model(imgs)
        loss, ce, sp  = total_loss(logits, lbls, model, lam)
        loss.backward()
        optimizer.step()
        n      = imgs.size(0)
        tot_s += loss.item() * n
        ce_s  += ce.item()   * n
        sp_s  += sp.item()   * n

    N = len(loader.dataset)
    return tot_s / N, ce_s / N, sp_s / N


def run_experiment(
    lam:          float,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    test_loader:  DataLoader,
    device:       torch.device,
    epochs:       int   = 30,
    lr:           float = 1e-3,
    patience:     int   = 7,
    verify_grads: bool  = False,
) -> Dict:
    print(f"\n{'='*62}")
    print(f"  Experiment  lambda = {lam}")
    print(f"{'='*62}")

    set_seed(SEED)
    model     = SelfPruningNet().to(device)
    optimizer = make_optimizer(model, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if verify_grads:
        verify_gradient_flow(model, train_loader, device, lam=lam)

    best_val_acc   = 0.0
    best_state     = None
    patience_count = 0

    for epoch in range(1, epochs + 1):
        tot, ce, sp = train_one_epoch(model, train_loader, optimizer, lam, device)
        val_acc     = evaluate(model, val_loader, device)
        sparsity    = compute_sparsity(model)
        scheduler.step()

        print(f"  Ep {epoch:02d}/{epochs} | "
              f"Loss {tot:.4f}  CE {ce:.4f}  lam*SP {lam*sp:.5f} | "
              f"Val {val_acc:.2f}%  Sparsity {sparsity:.1f}%")

        if val_acc > best_val_acc:
            best_val_acc   = val_acc
            best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= patience:
                print(f"  Early stop at epoch {epoch}.")
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()} if best_state else model.state_dict())
    test_acc = evaluate(model, test_loader, device)
    sparsity = compute_sparsity(model)
    gates    = collect_gate_values(model)

    print(f"\n  * Test Accuracy  : {test_acc:.2f}%")
    print(f"  * Sparsity Level : {sparsity:.2f}%")

    return {"lambda": lam, "test_acc": test_acc,
            "sparsity": sparsity, "gate_vals": gates, "model": model}


# ─────────────────────────────────────────────
# 8.  Plotting
# ─────────────────────────────────────────────

def plot_gate_distribution(
    results:   List[Dict],
    save_path: str = "gate_distribution.png",
) -> None:
    """
    Three-panel histogram, one per lambda.
    x-axis fixed to [0,1] so panels are comparable.
    Successful pruning: large spike near 0, cluster near 1.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, res in zip(axes, results):
        gates = res["gate_vals"].numpy()
        ax.hist(gates, bins=100, range=(0, 1), color="steelblue",
                edgecolor="white", linewidth=0.3, alpha=0.85)
        ax.set_title(
            f"lambda = {res['lambda']}\n"
            f"Accuracy: {res['test_acc']:.2f}%  |  Sparsity: {res['sparsity']:.2f}%",
            fontsize=11)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Gate Value", fontsize=10)
        ax.set_ylabel("Count",      fontsize=10)
        ax.axvline(0.01, color="red", linestyle="--", linewidth=1.2,
                   label="Prune threshold (0.01)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Distribution of Gate Values Across Lambda Settings",
                 fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved -> {save_path}")


def print_results_table(results: List[Dict]) -> None:
    header = f"{'Lambda':>10} | {'Test Acc (%)':>13} | {'Sparsity (%)':>13}"
    sep    = "-" * len(header)
    print(f"\n{sep}\n{header}\n{sep}")
    for r in results:
        print(f"{r['lambda']:>10} | {r['test_acc']:>13.2f} | {r['sparsity']:>13.2f}")
    print(sep)


# ─────────────────────────────────────────────
# 9.  Main
# ─────────────────────────────────────────────

def print_parameter_table(results: List[Dict], baseline: Dict) -> None:
    """Print effective parameter counts and model size reductions."""
    print(f"\n{'─'*72}")
    print(f"  {'Lambda':>8} | {'Active Weights':>16} | {'Pruned':>10} | "
          f"{'Size Reduction':>16} | {'Acc vs Baseline':>17}")
    print(f"{'─'*72}")
    baseline_acc = baseline["test_acc"]
    for r in results:
        pc   = r["param_counts"]
        diff = r["test_acc"] - baseline_acc
        sign = "+" if diff >= 0 else ""
        print(f"  {r['lambda']:>8} | {pc['active_weights']:>16,} | "
              f"{pc['pruned_weights']:>10,} | "
              f"{pc['size_reduction_pct']:>15.2f}% | "
              f"{sign}{diff:>+14.2f}%")
    print(f"{'─'*72}")
    print(f"  {'Baseline':>8} | {baseline['num_params']:>16,} | {'N/A':>10} | "
          f"{'0.00%':>16} | {'0.00%':>17}")
    print(f"{'─'*72}")


def main() -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader = get_cifar10_loaders(batch_size=256)

    # ── Step 1: Baseline (same architecture, no pruning) ──────────────────────
    baseline = run_baseline(
        train_loader=train_loader, val_loader=val_loader,
        test_loader=test_loader, device=device,
        epochs=30, lr=1e-3, patience=7,
    )

    # ── Step 2: Self-Pruning experiments ──────────────────────────────────────
    # Lambda values are in normalised scale (sparsity loss divided by N_gates).
    # Low=1.0 -> minimal pruning | Med=5.0 -> balanced | High=20.0 -> aggressive
    lambdas = [1.0, 5.0, 20.0]

    results = []
    for i, lam in enumerate(lambdas):
        res = run_experiment(
            lam=lam, train_loader=train_loader,
            val_loader=val_loader, test_loader=test_loader,
            device=device, epochs=30, lr=1e-3, patience=7,
            verify_grads=(i == 0),
        )

        # ── Step 3: Measure effective parameters BEFORE pruning ───────────────
        param_counts = count_effective_parameters(res["model"], threshold=1e-2)
        res["param_counts"] = param_counts
        print(f"\n  Parameter Counts (λ={lam}):")
        print(f"    Total params        : {param_counts['total_params']:,}")
        print(f"    Weight params       : {param_counts['weight_params']:,}")
        print(f"    Active weights      : {param_counts['active_weights']:,}")
        print(f"    Pruned weights      : {param_counts['pruned_weights']:,}")
        print(f"    Size reduction      : {param_counts['size_reduction_pct']:.2f}%")

        # ── Step 4: Apply hard inference-time pruning ─────────────────────────
        apply_inference_pruning(res["model"], threshold=1e-2)
        post_acc = evaluate(res["model"], test_loader, device)
        res["post_prune_acc"] = post_acc
        print(f"  Accuracy after hard pruning: {post_acc:.2f}%  "
              f"(was {res['test_acc']:.2f}%  delta={post_acc - res['test_acc']:+.2f}%)")

        results.append(res)

    # ── Step 5: Summary tables ─────────────────────────────────────────────────
    print_results_table(results)
    print_parameter_table(results, baseline)
    plot_gate_distribution(results, save_path="gate_distribution.png")
    print("\nDone. Check gate_distribution.png for the gate-value histograms.")


if __name__ == "__main__":
    main()
