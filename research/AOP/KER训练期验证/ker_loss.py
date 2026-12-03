"""Reference loss for training with a context-specific KER sign."""
import torch
from torch import Tensor


def directional_ker_loss(
    predicted_downstream_contrast: Tensor,
    observed_upstream_contrast: Tensor,
    ker_sign: Tensor,
    weight: Tensor,
    eligible: Tensor,
) -> Tensor:
    """Use independent early measurements only as fixed training labels.

    All tensors have the same shape. Use training-derived standardized units.
    Eligibility excludes ambiguous, unmatched or out-of-scope observations.
    The sign gives the expected change in the coded downstream variable
    when the coded upstream variable increases.
    """
    if not predicted_downstream_contrast.is_floating_point():
        raise ValueError("predicted downstream contrasts must be floating point")
    if eligible.dtype != torch.bool:
        raise ValueError("eligibility must be boolean")
    if any(t.shape != predicted_downstream_contrast.shape for t in
           (observed_upstream_contrast, ker_sign, weight, eligible)):
        raise ValueError("all inputs must have the same shape")

    # Index before arithmetic to keep unavailable entries out of gradients.
    downstream = predicted_downstream_contrast[eligible]
    upstream = observed_upstream_contrast.detach()[eligible]
    sign = ker_sign.detach()[eligible]
    weights = weight.detach()[eligible]
    if any(not torch.isfinite(value).all() for value in
           (downstream, upstream, sign, weights)):
        raise ValueError("eligible entries must be finite")
    if not ((sign == 1) | (sign == -1)).all():
        raise ValueError("eligible KER signs must be +1 or -1")
    if (weights < 0).any() or (upstream == 0).any():
        raise ValueError("weights must be nonnegative and direction must be observed")

    direction = sign * upstream.sign()
    penalty = torch.relu(-direction * downstream).square()
    total_weight = weights.sum()
    normalizer = torch.where(total_weight > 0, total_weight, torch.ones_like(total_weight))
    return (weights * penalty).sum() / normalizer

