"""Deterministic engineering-rule baseline and synthetic-data artefact checks.

Two rule sets are kept separate on purpose:

``cop_limits``      single-sensor limits supplied by the process engineer
                    (``eblnn-benchmark/config/cop_safety_pilot_config.yaml``).
``generator_rules`` the acceptance rules that *generated* the synthetic
                    scenarios (``dataset/edge_cases_cop_v3_meta.json``). A rule
                    baseline using these is circular by construction and is
                    reported only to quantify that circularity.

Rules are evaluated in physical units. A window alarms if any time step
satisfies the full conjunction of a rule's conditions. S6 (fuel contamination)
is defined through an effective-LHV ratio that is not observable from the nine
sensors, so no sensor rule exists for it and it is reported as not expressible.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from .data import SCENARIOS, SENSOR_ORDER

COP_LIMITS = {
    "fuel_gas_pressure_high": [("FGPressure", ">", 3.0)],
    "coil_outlet_temperature_high": [("OutletT", ">", 468.0)],
    "bridgewall_temperature_high": [("Bridgewall", ">", 1000.0)],
    "draft_pressure_high": [("DraftP", ">", 10.0)],
}
COP_LIMITS_WITH_LOW_O2 = {**COP_LIMITS, "excess_oxygen_low": [("ExcessO2", "<", 1.0)]}

GENERATOR_RULES = {
    "S1_flame_out": [("OutletT", "<", 250.0), ("ExcessO2", "<", 1.0), ("FGFlow", ">", 1800.0)],
    "S2_air_leak": [("DraftP", "<", -9.0), ("ExcessO2", ">", 6.0)],
    "S3_tube_rupture": [("OutletT", ">", 460.0)],
    "S4_positive_pressure": [("DraftP", ">", 10.0)],
    "S5_fuel_trip": [("FGFlow", "<", 50.0), ("FGPressure", "<", 0.8), ("DELTA_T", "<", 10.0)],
}


def _column(x: np.ndarray, name: str) -> np.ndarray:
    if name == "DELTA_T":
        return x[..., SENSOR_ORDER.index("OutletT")] - x[..., SENSOR_ORDER.index("InletT")]
    return x[..., SENSOR_ORDER.index(name)]


def rule_alarm(x_physical: np.ndarray, conditions: list[tuple]) -> np.ndarray:
    """Boolean (N,) alarm for windows of physical units with shape (N, T, F)."""
    hit = np.ones(x_physical.shape[:2], dtype=bool)
    for name, op, limit in conditions:
        col = _column(x_physical, name)
        hit &= (col > limit) if op == ">" else (col < limit)
    return hit.any(axis=1)


def any_rule_alarm(x_physical: np.ndarray, rules: dict) -> np.ndarray:
    alarm = np.zeros(len(x_physical), dtype=bool)
    for conditions in rules.values():
        alarm |= rule_alarm(x_physical, conditions)
    return alarm


def evaluate_rules(hist_test: np.ndarray, synth_test: np.ndarray, scenario_ids: np.ndarray) -> dict:
    """Alarm rates of every rule set on held-out historical and scenario windows.

    ``tpr`` uses the union of all rules in the set (the detector's alarm); for the
    generator rules ``own_rule_tpr`` uses only the rule that generated that scenario.
    """
    out = {}
    for set_name, rules in (("cop_limits", COP_LIMITS), ("cop_limits_with_low_o2", COP_LIMITS_WITH_LOW_O2),
                            ("generator_rules", GENERATOR_RULES)):
        hist_alarm = any_rule_alarm(hist_test, rules)
        entry = {"false_positive_rate_historical_test": float(hist_alarm.mean()), "scenarios": {}}
        for k, name in enumerate(SCENARIOS):
            sel = synth_test[scenario_ids == k]
            alarm = any_rule_alarm(sel, rules)
            tpr = float(alarm.mean())
            entry["scenarios"][name] = {
                "tpr": tpr,
                "auroc_binary_alarm": float((tpr + 1.0 - entry["false_positive_rate_historical_test"]) / 2.0),
                "expressible": not (name == "S6_fuel_contamination" and set_name == "generator_rules"),
            }
            if set_name == "generator_rules":
                own = GENERATOR_RULES.get(name)
                entry["scenarios"][name]["own_rule_tpr"] = None if own is None else float(rule_alarm(sel, own).mean())
        out[set_name] = entry
    return out


# ----------------------------------------------------------------------------
# Synthetic-data artefact checks
# ----------------------------------------------------------------------------

def window_features(x: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per-window level and dynamics descriptors from physical-unit windows."""
    mean, std = x.mean(1), x.std(1)
    centred = x - mean[:, None, :]
    lag1 = (centred[:, :-1] * centred[:, 1:]).mean(1) / np.maximum(std ** 2, 1e-12)
    rng = x.max(1) - x.min(1)
    names = [f"{kind}_{s}" for kind in ("mean", "std", "lag1", "range") for s in SENSOR_ORDER]
    return np.concatenate([mean, std, lag1, rng], axis=1), names


def artefact_report(hist: dict, synth: dict) -> dict:
    """How easily can synthetic windows be told apart from historical ones?

    Scores use classifiers fitted on training windows and evaluated on held-out
    test windows. ``dynamics_only`` drops all level information (means, ranges)
    and keeps only within-window std and lag-1 autocorrelation.
    """
    def table(split):
        hx, _ = window_features(hist[split]["x"])
        sx, names = window_features(synth[split]["x"])
        return np.r_[hx, sx], np.r_[np.zeros(len(hx)), np.ones(len(sx))], names

    xtr, ytr, names = table("train")
    xte, yte, _ = table("test")
    report = {"n_train": len(ytr), "n_test": len(yte), "test_prevalence_synthetic": float(yte.mean())}

    def fit_score(columns):
        scaler = StandardScaler().fit(xtr[:, columns])
        clf = LogisticRegression(max_iter=2000).fit(scaler.transform(xtr[:, columns]), ytr)
        return float(roc_auc_score(yte, clf.decision_function(scaler.transform(xte[:, columns]))))

    all_cols = list(range(len(names)))
    dyn_cols = [i for i, n in enumerate(names) if n.startswith(("std_", "lag1_"))]
    report["logistic_all_features_auroc"] = fit_score(all_cols)
    report["logistic_dynamics_only_auroc"] = fit_score(dyn_cols)

    single = {n: float(roc_auc_score(yte, xte[:, i])) for i, n in enumerate(names)}
    single = {n: max(a, 1 - a) for n, a in single.items()}
    best = sorted(single.items(), key=lambda kv: -kv[1])
    report["best_single_feature"] = {"feature": best[0][0], "auroc": best[0][1]}
    report["n_single_features_auroc_ge_0.99"] = int(sum(a >= 0.99 for a in single.values()))
    report["single_feature_auroc"] = single

    lo = hist["train"]["x"].reshape(-1, len(SENSOR_ORDER)).min(0)
    hi = hist["train"]["x"].reshape(-1, len(SENSOR_ORDER)).max(0)
    per_scenario = {}
    for k, name in enumerate(SCENARIOS):
        sel = synth["test"]["x"][synth["test"]["scenario"] == k]
        outside = ((sel < lo) | (sel > hi)).any(axis=(1, 2))
        per_scenario[name] = {
            "fraction_windows_outside_historical_train_range": float(outside.mean()),
            "per_channel_fraction_outside": {s: float(((sel[..., j] < lo[j]) | (sel[..., j] > hi[j])).any(1).mean())
                                             for j, s in enumerate(SENSOR_ORDER)},
        }
    report["per_scenario"] = per_scenario
    hmean = hist["train"]["x"].reshape(-1, len(SENSOR_ORDER)).mean(0)
    hstd = hist["train"]["x"].reshape(-1, len(SENSOR_ORDER)).std(0)
    report["mean_shift_in_historical_sd"] = {
        name: {s: float((synth["train"]["x"][synth["train"]["scenario"] == k][..., j].mean() - hmean[j]) / hstd[j])
               for j, s in enumerate(SENSOR_ORDER)}
        for k, name in enumerate(SCENARIOS)
    }
    h_lag = window_features(hist["train"]["x"])[0][:, 2 * len(SENSOR_ORDER):3 * len(SENSOR_ORDER)].mean(0)
    report["mean_lag1_autocorrelation"] = {
        "historical": dict(zip(SENSOR_ORDER, map(float, h_lag))),
        **{name: dict(zip(SENSOR_ORDER, map(float, window_features(
            synth["train"]["x"][synth["train"]["scenario"] == k])[0][:, 2 * len(SENSOR_ORDER):3 * len(SENSOR_ORDER)].mean(0))))
           for k, name in enumerate(SCENARIOS)},
    }
    return report
