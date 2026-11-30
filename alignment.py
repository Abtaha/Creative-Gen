"""Robust target-view depth alignment with spatially held-out overlap."""

from dataclasses import dataclass

import torch

from geometry import valid_depth_mask


@dataclass(frozen=True)
class Fit:
    method: str
    scale: float
    offset: float
    inlier_fraction: float
    train_mae: float
    heldout_mae: float
    heldout_relative: float
    heldout_p90_relative: float
    valid: bool

    def apply(self, predicted: torch.Tensor) -> torch.Tensor:
        if self.method == "inverse":
            inverse = self.scale / predicted + self.offset
            return torch.where(inverse > 0, inverse.reciprocal(), torch.nan)
        return self.scale * predicted + self.offset


@dataclass(frozen=True)
class Alignment:
    selected: Fit | None
    fits: tuple[Fit, ...]
    train_count: int
    heldout_count: int


def _robust_linear(x: torch.Tensor, y: torch.Tensor, affine: bool) -> tuple[float, float]:
    a = (y / x).median()
    b = (y - a * x).median() if affine else a.new_zeros(())
    for _ in range(12):
        residual = y - (a * x + b)
        mad = (residual - residual.median()).abs().median()
        cutoff = torch.maximum(2.0 * mad, y.abs().median() * 0.005)
        weights = (cutoff / residual.abs().clamp_min(1e-12)).clamp(max=1)
        if affine:
            xm = (weights * x).sum() / weights.sum()
            ym = (weights * y).sum() / weights.sum()
            dx = x - xm
            a = (weights * dx * (y - ym)).sum() / (weights * dx.square()).sum().clamp_min(1e-12)
            b = ym - a * xm
        else:
            a = (weights * x * y).sum() / (weights * x.square()).sum()
    return float(a), float(b)


def align_depth(
    predicted: torch.Tensor, observed: torch.Tensor, support: torch.Tensor, *,
    block: int = 32, min_overlap: int = 128, max_relative: float = 0.30,
) -> Alignment:
    """Fit on spatial blocks and select using held-out relative error."""
    if predicted.shape != observed.shape or observed.shape != support.shape or predicted.ndim != 2:
        raise ValueError("Expected matching H×W depth and support arrays.")
    if block < 1 or min_overlap < 10:
        raise ValueError("Invalid block size or overlap minimum.")
    reliable = (
        support & valid_depth_mask(predicted, 0.12)
        & valid_depth_mask(observed.masked_fill(~support, torch.nan), 0.10)
    )
    rows, cols = reliable.nonzero(as_tuple=True)
    hold = ((rows // block + 2 * (cols // block)) % 5) == 0
    p, q = predicted[rows, cols], observed[rows, cols]
    if len(p) < min_overlap or min(int(hold.sum()), int((~hold).sum())) < min_overlap // 5:
        return Alignment(None, (), int((~hold).sum()), int(hold.sum()))

    # Bound fitting cost independently of image resolution with deterministic sampling.
    x, y = p[~hold], q[~hold]
    x, y = x[::max(1, len(x) // 40_000)], y[::max(1, len(y) // 40_000)]
    x, y = x.double(), y.double()
    test_x, test_y = p[hold], q[hold]
    quantiles = x.new_tensor([0.05, 0.10, 0.50, 0.90, 0.95])
    low, q10, mid, q90, high = torch.quantile(x, quantiles)
    well_spread = bool(q90 - q10 > 0.10 * mid)
    train_bounds = torch.stack((low, high))
    fits = []
    for method in ("metric", "scale", "affine", "inverse"):
        params = (1.0, 0.0)
        if method != "metric":
            u, v = (x.reciprocal(), y.reciprocal()) if method == "inverse" else (x, y)
            params = _robust_linear(u, v, method != "scale")
        provisional = Fit(method, *params, 0, 0, 0, 0, 0, False)
        train = provisional.apply(x)
        test = provisional.apply(test_x)
        train_resid, test_resid = (train - y).abs(), (test - test_y).abs()
        relative = (test_resid / test_y).nan_to_num(nan=torch.inf)
        bounds = provisional.apply(train_bounds) / train_bounds
        median = float(relative.median())
        p90 = float(torch.quantile(relative, 0.9)) if torch.isfinite(relative).all() else float("inf")
        inliers = float(((train_resid / y) < 0.15).float().mean())
        valid = (
            0.2 <= params[0] <= 5.0 and bool(((bounds >= 0.25) & (bounds <= 4)).all())
            and (method in ("metric", "scale") or well_spread)
            and bool((torch.isfinite(test) & (test > 0)).all())
            and median <= max_relative and p90 <= 0.65 and inliers >= 0.35
        )
        fits.append(Fit(method, *params, inliers, float(train_resid.mean()),
                       float(test_resid.mean()), median, p90, valid))

    selected = None
    for fit in fits:
        if not fit.valid:
            continue
        if selected is None or (
            fit.heldout_relative + 0.002 < selected.heldout_relative
            and fit.heldout_p90_relative <= selected.heldout_p90_relative + 0.01
            and fit.heldout_mae <= selected.heldout_mae * 1.02
        ):
            selected = fit
    return Alignment(selected, tuple(fits), int((~hold).sum()), int(hold.sum()))
