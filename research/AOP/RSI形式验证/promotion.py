"""Admission decision for one validation panel with frozen CellEval references."""
from math import isfinite

def assess(parent, candidate, *, lower_bound=None, min_gain=0.0, guards_passed=None, cost_within_budget=None):
    if not isfinite(min_gain) or min_gain < 0:
        raise ValueError('Minimum gain must be finite and nonnegative')
    scores=(parent, candidate)
    if any(x is None or not isfinite(x) for x in scores):
        return {'promote': False, 'reason': 'incomplete_six_metric_score'}
    if lower_bound is None or not isfinite(lower_bound):
        return {'promote': False, 'reason': 'missing_validated_lower_bound'}
    gain=candidate-parent
    if lower_bound > gain:
        raise ValueError('A lower confidence bound of the form estimate minus radius cannot exceed the estimate')
    if lower_bound <= min_gain:
        return {'promote': False, 'reason': 'gain_below_threshold'}
    if guards_passed is not True or cost_within_budget is not True:
        return {'promote': False, 'reason': 'quality_or_cost_criteria_unverified'}
    return {'promote': True, 'reason': 'accepted', 'gain':gain,'lower_bound':lower_bound}
