from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Any


@dataclass
class Rule:
    name: str
    type: str
    severity: str
    thresholds: dict[str, float]


@dataclass
class ModelProfile:
    shift_threshold: float
    entropy_min: float
    entropy_max: float
    dead_zone_tail_mass_min: float
    rot_drift_threshold: float


def _profile_for_model(model_name: str) -> ModelProfile:
    normalized = model_name.lower()
    if "llama" in normalized:
        return ModelProfile(0.22, 0.2, 3.4, 0.03, 0.75)
    if "mistral" in normalized:
        return ModelProfile(0.2, 0.18, 3.3, 0.03, 0.72)
    if "gemma" in normalized:
        return ModelProfile(0.24, 0.22, 3.55, 0.025, 0.78)
    return ModelProfile(0.2, 0.15, 3.2, 0.03, 0.7)


def _l1_distance(a: list[float], b: list[float]) -> float:
    size = min(len(a), len(b))
    if size == 0:
        return 0.0
    return sum(abs(a[i] - b[i]) for i in range(size)) / size


class AnomalyEngine:
    def __init__(self, rules: list[Rule], model_name: str = "unknown"):
        self.rules = rules
        self.profile = _profile_for_model(model_name)
        self.previous: dict[tuple[int, int], list[float]] = {}
        self.entropy_history: dict[tuple[int, int], deque[float]] = defaultdict(lambda: deque(maxlen=128))
        self.distance_history: dict[tuple[int, int], deque[float]] = defaultdict(lambda: deque(maxlen=128))
        self.last_emitted: dict[tuple[str, int, int], int] = {}

    @classmethod
    def default(cls, model_name: str = "unknown") -> "AnomalyEngine":
        profile = _profile_for_model(model_name)
        return cls(
            rules=[
                Rule(
                    name="shift-default",
                    type="shift",
                    severity="medium",
                    thresholds={
                        "distance_threshold": profile.shift_threshold,
                        "std_multiplier": 2.0,
                        "cooldown_tokens": 3,
                        "warmup": 4,
                        "min_token_index": 2,
                    },
                ),
                Rule(
                    name="dispersion-default",
                    type="dispersion",
                    severity="medium",
                    thresholds={
                        "max_entropy": profile.entropy_max,
                        "min_entropy": profile.entropy_min,
                        "cooldown_tokens": 2,
                        "warmup": 6,
                        "std_multiplier": 2.2,
                        "min_token_index": 3,
                    },
                ),
                Rule(
                    name="dead-zone-default",
                    type="dead_zone",
                    severity="high",
                    thresholds={
                        "tail_mass_min": profile.dead_zone_tail_mass_min,
                        "tail_fraction": 0.2,
                        "min_source_len": 24,
                        "cooldown_tokens": 4,
                        "min_token_index": 3,
                    },
                ),
                Rule(
                    name="rot-default",
                    type="rot",
                    severity="medium",
                    thresholds={
                        "window": 8,
                        "drift_threshold": profile.rot_drift_threshold,
                        "min_tokens": 16,
                        "cooldown_tokens": 6,
                    },
                ),
            ],
            model_name=model_name,
        )

    @classmethod
    def from_db_rows(cls, rows: list[Any], model_name: str = "unknown") -> "AnomalyEngine":
        if not rows:
            return cls.default(model_name=model_name)

        rules = [
            Rule(name=row.name, type=row.type.value if hasattr(row.type, "value") else str(row.type), severity=row.severity, thresholds=row.thresholds)
            for row in rows
            if row.enabled
        ]
        return cls(rules=rules if rules else cls.default(model_name=model_name).rules, model_name=model_name)

    def _cooldown_ok(self, rule: Rule, key: tuple[int, int], token_index: int) -> bool:
        cooldown = int(rule.thresholds.get("cooldown_tokens", 0))
        if cooldown <= 0:
            return True
        last = self.last_emitted.get((rule.name, key[0], key[1]))
        if last is None:
            return True
        return (token_index - last) >= cooldown

    def _mark_emitted(self, rule: Rule, key: tuple[int, int], token_index: int) -> None:
        self.last_emitted[(rule.name, key[0], key[1])] = token_index

    def evaluate(
        self,
        token_index: int,
        layer: int,
        head: int,
        weights: list[float],
        entropy: float,
    ) -> list[dict]:
        key = (layer, head)
        history = self.entropy_history[key]
        history.append(entropy)

        anomalies: list[dict] = []
        prev = self.previous.get(key)

        for rule in self.rules:
            min_token_index = int(rule.thresholds.get("min_token_index", 0))
            if token_index < min_token_index:
                continue
            if not self._cooldown_ok(rule, key, token_index):
                continue

            if rule.type == "shift" and prev is not None:
                distance = _l1_distance(prev, weights)
                distance_hist = self.distance_history[key]
                distance_hist.append(distance)

                base_threshold = float(rule.thresholds.get("distance_threshold", self.profile.shift_threshold))
                std_multiplier = float(rule.thresholds.get("std_multiplier", 2.0))
                warmup = int(rule.thresholds.get("warmup", 4))

                dynamic_threshold = base_threshold
                if len(distance_hist) >= warmup:
                    avg = mean(distance_hist)
                    std = pstdev(distance_hist)
                    dynamic_threshold = max(base_threshold, avg + (std_multiplier * std))

                if distance > dynamic_threshold:
                    confidence = min(1.0, (distance - dynamic_threshold) / max(dynamic_threshold, 1e-6) + 0.5)
                    anomalies.append(
                        {
                            "type": "shift",
                            "severity": rule.severity,
                            "confidence": confidence,
                            "evidence": {
                                "layer": layer,
                                "head": head,
                                "distance": round(distance, 6),
                                "threshold": round(dynamic_threshold, 6),
                                "token_index": token_index,
                                "rule": rule.name,
                            },
                        }
                    )
                    self._mark_emitted(rule, key, token_index)

            elif rule.type == "dispersion":
                warmup = int(rule.thresholds.get("warmup", 6))
                std_multiplier = float(rule.thresholds.get("std_multiplier", 2.2))
                max_entropy = float(rule.thresholds.get("max_entropy", self.profile.entropy_max))
                min_entropy = float(rule.thresholds.get("min_entropy", self.profile.entropy_min))

                dynamic_min = min_entropy
                dynamic_max = max_entropy
                if len(history) >= warmup:
                    avg = mean(history)
                    std = pstdev(history)
                    dynamic_min = max(min_entropy, avg - (std_multiplier * std))
                    dynamic_max = min(max_entropy, avg + (std_multiplier * std))

                if entropy > dynamic_max or entropy < dynamic_min:
                    deviation = abs(entropy - (dynamic_max if entropy > dynamic_max else dynamic_min))
                    confidence = min(1.0, deviation / max(dynamic_max, 1e-6) + 0.4)
                    anomalies.append(
                        {
                            "type": "dispersion",
                            "severity": rule.severity,
                            "confidence": confidence,
                            "evidence": {
                                "layer": layer,
                                "head": head,
                                "entropy": round(entropy, 6),
                                "max_entropy": round(dynamic_max, 6),
                                "min_entropy": round(dynamic_min, 6),
                                "token_index": token_index,
                                "rule": rule.name,
                            },
                        }
                    )
                    self._mark_emitted(rule, key, token_index)

            elif rule.type == "dead_zone":
                tail_fraction = float(rule.thresholds.get("tail_fraction", 0.2))
                tail_mass_min = float(rule.thresholds.get("tail_mass_min", self.profile.dead_zone_tail_mass_min))
                min_source_len = int(rule.thresholds.get("min_source_len", 24))
                if len(weights) < min_source_len:
                    continue

                start = int((1.0 - tail_fraction) * len(weights))
                tail_mass = sum(weights[start:])
                if tail_mass < tail_mass_min:
                    confidence = min(1.0, (tail_mass_min - tail_mass) / max(tail_mass_min, 1e-6) + 0.4)
                    anomalies.append(
                        {
                            "type": "dead_zone",
                            "severity": rule.severity,
                            "confidence": confidence,
                            "evidence": {
                                "layer": layer,
                                "head": head,
                                "tail_mass": round(tail_mass, 6),
                                "tail_mass_min": tail_mass_min,
                                "tail_fraction": tail_fraction,
                                "token_index": token_index,
                                "rule": rule.name,
                            },
                        }
                    )
                    self._mark_emitted(rule, key, token_index)

            elif rule.type == "rot":
                window = int(rule.thresholds.get("window", 8))
                min_tokens = int(rule.thresholds.get("min_tokens", 16))
                drift_threshold = float(rule.thresholds.get("drift_threshold", self.profile.rot_drift_threshold))
                if token_index >= min_tokens and len(history) >= window:
                    span = list(history)[-window:]
                    drift = span[-1] - span[0]
                    if drift > drift_threshold:
                        confidence = min(1.0, drift / max(drift_threshold, 1e-6))
                        anomalies.append(
                            {
                                "type": "rot",
                                "severity": rule.severity,
                                "confidence": confidence,
                                "evidence": {
                                    "layer": layer,
                                    "head": head,
                                    "entropy_start": round(span[0], 6),
                                    "entropy_end": round(span[-1], 6),
                                    "drift": round(drift, 6),
                                    "drift_threshold": drift_threshold,
                                    "token_index": token_index,
                                    "rule": rule.name,
                                },
                            }
                        )
                        self._mark_emitted(rule, key, token_index)

        self.previous[key] = list(weights)
        return anomalies
