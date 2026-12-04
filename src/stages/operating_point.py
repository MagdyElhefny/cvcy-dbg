"""Stage: choose and justify the threshold.

TODO (Step 5):
  - apply the rule in cfg.operating_point (keep both error rates under their limits,
    then log as many passages automatically as possible)
  - choose the threshold on some animal folds and report its rates on the others,
    so the reported numbers are never the ones the threshold was tuned on
  - state what the farm should expect at its herd size, and how it changes as the herd grows
"""


def run(ctx):
    op = ctx.cfg["operating_point"]
    print(f"  rule: wrong cow <= {op['max_wrong_cow_rate']}, "
          f"unregistered accepted <= {op['max_unknown_accepted_rate']} (not implemented yet)")
    return {"threshold": None, "rule": op, "status": "not implemented yet"}
