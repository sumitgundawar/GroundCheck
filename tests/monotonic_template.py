"""Reusable property checks for the safety contract. A later model task imports these and supplies
its own rule function and model function."""

from __future__ import annotations

from app.models.base import VERDICT_ORDER

import random


def never_more_permissive(off: str, on: str, order=VERDICT_ORDER) -> bool:
    return order[on] >= order[off]


def check_status_monotonic(rule_fn, model_fn, apply, inputs, order=VERDICT_ORDER) -> None:
    """For every input, the verdict with the model enforced is at least as strict as with it off.
    rule_fn(x) -> status, model_fn(x) -> ModelVeto|None, apply(status, veto) -> (final, changed)."""
    for x in inputs:
        rule = rule_fn(x)
        final, _ = apply(rule, model_fn(x))
        assert never_more_permissive(rule, final, order), (x, rule, final)


def check_span_superset(rule_fn, model_fn, combine, inputs) -> None:
    for x in inputs:
        rule = set(map(tuple, rule_fn(x)))
        assert rule <= set(combine(rule_fn(x), model_fn(x))), x


def random_statuses(n: int, seed: int = 0):
    rng = random.Random(seed)
    return [rng.choice(list(VERDICT_ORDER)) for _ in range(n)]
