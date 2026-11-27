"""Bounded visual evidence and diverse instance proposals, without oracle data."""

import math


class TargetEvidenceMemory:
    """Keep recent crops across heading changes, with explicit age and pose."""

    def __init__(self, max_age_actions=8, max_nodes=96):
        self.max_age_actions = max_age_actions
        self.max_nodes = max_nodes
        self.crops = {}

    def update(self, evidence, step, pose):
        for key, value in evidence.items():
            self.crops[key] = {**value, "observed_action": step, "observed_pose": list(pose)}
        self.crops = {key: value for key, value in self.crops.items()
                      if 0 <= step - value["observed_action"] <= self.max_age_actions}
        self.crops = dict(sorted(self.crops.items(),
                                key=lambda item: item[1]["observed_action"], reverse=True)[:self.max_nodes])
        return {key: {**value, "age_actions": step - value["observed_action"],
                      "current_view": key in evidence}
                for key, value in self.crops.items()}


def diverse_candidates(candidates, pose, evidence, limit=16):
    """Round-robin spatial/height bins so confidence duplicates cannot hide views.

    This ranks observations, not task-instance matches. Appearance discrimination
    remains the planner's responsibility. Recent crops are preferred within bins.
    """
    bins = {}
    ranked = sorted(candidates, key=lambda item: (
        -int(item["node_id"] in evidence),
        -int(evidence.get(item["node_id"], {}).get("current_view", False)),
        -int(item.get("semantic_overlap", 0)),
        int(item.get("confirmation_attempts", 0)),
        -float(item.get("confidence", 0.)),
        float(item.get("distance_m", 0.)), item["node_id"]))
    for item in ranked:
        xyz = item.get("centroid", pose)
        angle = math.atan2(xyz[1] - pose[1], xyz[0] - pose[0])
        sector = int(math.floor((angle + math.pi) / (math.pi / 2))) % 4
        height = int(math.floor((xyz[2] - pose[2] + 1.) / 2.))
        bins.setdefault((sector, height), []).append(item)
    result = []
    while bins and len(result) < limit:
        for key in list(bins):
            result.append(bins[key].pop(0))
            if not bins[key]:
                del bins[key]
            if len(result) == limit:
                break
    return result


def candidate_freshness(candidate, step):
    age = max(0, step - int(candidate.get("last_seen_step", step)))
    return {**candidate, "last_seen_age_actions": age,
            "confirmation_ready": bool(candidate.get("confirmation_ready", True) and age <= 8),
            "stale_single_view": candidate.get("observations", 1) < 2 and age > 12}
