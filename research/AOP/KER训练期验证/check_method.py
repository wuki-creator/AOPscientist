"""Check gradients, the projection guarantee, and a wrong-sign counterexample."""
import json
from pathlib import Path
import numpy as np
import torch
from ker_loss import directional_ker_loss


def check_gradient():
    prediction = torch.tensor([-2.0, 2.0, 2.0, float("nan")], requires_grad=True)
    upstream = torch.tensor([1.0, 1.0, -1.0, float("nan")], requires_grad=True)
    sign = torch.tensor([1., 1., 1., float("nan")])
    weight = torch.tensor([1., 1., 2., float("nan")], requires_grad=True)
    eligible = torch.tensor([True, True, True, False])
    loss = directional_ker_loss(prediction, upstream, sign, weight, eligible)
    assert torch.isclose(loss, torch.tensor(3.))
    loss.backward()
    assert torch.allclose(prediction.grad, torch.tensor([-1., 0., 2., 0.]))
    assert upstream.grad is None and weight.grad is None
    blank = directional_ker_loss(prediction, upstream, sign, weight, torch.zeros_like(eligible))
    assert blank.item() == 0.0
    return {'loss': loss.item(), 'gradient': prediction.grad.tolist(), 'empty_mask_loss': blank.item()}


def check_projection():
    # Artificial estimation errors, with no biological data.
    rng = np.random.default_rng(2819)
    estimation_error = rng.normal(0., .35, 200_000)
    records = []
    for name, true_slope in [('valid_prior', .20), ('wrong_prior', -.45)]:
        unconstrained = true_slope + estimation_error
        projected = np.maximum(0., unconstrained)
        base_risk = (unconstrained-true_slope)**2
        constrained_risk = (projected-true_slope)**2
        if name == 'valid_prior':
            assert np.all(constrained_risk <= base_risk + 1e-12)
        else:
            assert constrained_risk.mean()>base_risk.mean()
        records.append(dict(scenario=name,assumed_sign=1,true_slope=true_slope,
                            baseline_mse=float(base_risk.mean()),
                            projected_mse=float(constrained_risk.mean()),
                            draws=len(estimation_error)))
    return records


if __name__ == '__main__':
    output = {'purpose': 'Numerical checks using synthetic values', 'loss_check': check_gradient(),
              'risk_check': check_projection()}
    path = Path(__file__).resolve().parent / 'method_check.json'
    path.write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output, indent=2))

