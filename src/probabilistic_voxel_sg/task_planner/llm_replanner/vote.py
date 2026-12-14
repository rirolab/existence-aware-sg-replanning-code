"""Majority voting over valid plans and over KEEP/REPLAN decisions."""
from collections import Counter


def plan_key(result):
    return (tuple(sorted(result.assumptions)), tuple((a.action, a.object_id, a.reference_id) for a in result.actions))


def coarse_key(result):
    """First skill and the order in which objects are placed (groups near-identical plans)."""
    first = result.actions[0] if result.actions else None
    first = None if first is None else (first.action, first.object_id, first.reference_id)
    return first, tuple(a.object_id for a in result.actions if a.is_place)


def vote_plans(candidates):
    """candidates: [(sample_index, temperature, CheckResult)] all valid -> (chosen candidate, table).

    Plans that give up fewer objects (shorter unreachable list) come first: a valid plan that drops
    part of the instruction must not win over a valid plan that completes it just by being more
    numerous. Among those, the most identical plans win; ties -> more votes for the same first skill
    and placing order, then the shorter plan, then the lower temperature.
    """
    fewest = min(len(c[2].unreachable) for c in candidates)
    dropped = sum(len(c[2].unreachable) > fewest for c in candidates)
    candidates = [c for c in candidates if len(c[2].unreachable) == fewest]
    exact = Counter(plan_key(c[2]) for c in candidates)
    coarse = Counter(coarse_key(c[2]) for c in candidates)
    ranked = sorted(candidates, key=lambda c: (-exact[plan_key(c[2])], -coarse[coarse_key(c[2])],
                                               len(c[2].actions), c[1], c[0]))
    chosen = ranked[0]
    table = {"groups": sorted(exact.values(), reverse=True), "chosen_votes": exact[plan_key(chosen[2])],
             "chosen_coarse_votes": coarse[coarse_key(chosen[2])], "valid": len(candidates) + dropped,
             "set_aside_for_more_unreachable": dropped}
    return chosen, table


def vote_decisions(decisions):
    """decisions: ["KEEP"|"REPLAN"|None] -> (decision, counts). No valid vote or a tie -> REPLAN."""
    counts = Counter(d for d in decisions if d in ("KEEP", "REPLAN"))
    decision = "KEEP" if counts["KEEP"] > counts["REPLAN"] else "REPLAN"
    return decision, {"KEEP": counts["KEEP"], "REPLAN": counts["REPLAN"],
                      "invalid": sum(d not in ("KEEP", "REPLAN") for d in decisions)}
