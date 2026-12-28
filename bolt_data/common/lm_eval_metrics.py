"""Metric-key lookup for lm_eval results.

`simple_evaluate` keys each task's results by "<metric>,<filter>", so the filter
name from the task YAML is part of the key. That name drifts between lm_eval
versions and between upstream and the fork -- mbpp_plus_instruct reports
"pass_at_1,none" under lm_eval 0.4.10 but "pass_at_1,extract_code" under a task
YAML that runs an extraction filter -- and a hardcoded key then KeyErrors even
though the metric was computed. Match on the metric half instead and take
whichever filter the task actually ran.
"""

import logging


def resolve_metric_key(res: dict, metric_name: str) -> str:
    """Return the key in `res` holding `metric_name`, tolerating a renamed filter."""

    if metric_name in res:
        return metric_name

    metric = metric_name.split(",")[0]
    candidates = [key for key in res if key.split(",")[0] == metric]

    if len(candidates) != 1:
        raise KeyError(
            f"No unique result key for metric {metric_name!r}; "
            f"candidates={candidates}, available={sorted(res)}"
        )

    logging.warning(
        f"Metric key {metric_name!r} not in results -- using {candidates[0]!r}. "
        f"The task ran a different filter than expected, so these scores may not "
        f"be comparable with ones collected earlier."
    )

    return candidates[0]


def stderr_key(metric_key: str) -> str:
    """"math_verify,none" -> "math_verify_stderr,none"."""

    metric, filt = metric_key.split(",")

    return f"{metric}_stderr,{filt}"
