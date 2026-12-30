"""Out-of-sample accuracy, class-balance, EventStudy bridge & Consistency Guard benchmark test."""

from __future__ import annotations

from src.experiments.accuracy_audit import run_post_fix_accuracy_audit


def test_post_fix_accuracy_and_quality_gates() -> None:
    df = run_post_fix_accuracy_audit(save_csv=False)
    assert not df.empty

    for window in ("Val_2025", "Test_2026"):
        sub = df[df["window"] == window]
        for model_name in (
            "ML_Ensemble3C_AllFeat",
            "M5_PostFix_Rule",
            "M7_DebateR2_Veto_PostFix",
            "M8_Ensemble3C_DebateR2_Veto",
        ):
            row = sub[sub["model"] == model_name]
            assert len(row) == 1, f"Missing {model_name} for {window}"
            r = row.iloc[0]

            assert int(r["n_samples"]) >= 200
            assert float(r["macro_f1"]) >= 0.30, f"{window}/{model_name} macro_f1 too low: {r['macro_f1']}"
            assert float(r["binary_up_accuracy"]) > 0.50, f"{window}/{model_name} bin_up_acc <= 0.50"

            if model_name != "ML_Ensemble3C_AllFeat":
                # Verify zero SIDEWAYS collapse (all 3 classes actively predicted)
                assert float(r["pct_pred_sideways"]) < 0.75, f"{window}/{model_name} collapsed to SIDEWAYS"
                assert float(r["pct_pred_up"]) > 0.05, f"{window}/{model_name} predicts almost no UP"
                assert float(r["pct_pred_down"]) > 0.05, f"{window}/{model_name} predicts almost no DOWN"

                # Verify bug fixes are actively firing on real OOS data
                assert int(r["event_prior_hits"]) > 0, f"{window}/{model_name} EventStudy bridge did not fire"
                assert float(r["dissent_populated_pct"]) > 0.0, f"{window}/{model_name} empty dissent summaries"
                assert int(r["hard_veto_violations"]) == 0, f"{window}/{model_name} HARD_VETO invariant violated"
                assert int(r["consistency_warnings"]) == 0, f"{window}/{model_name} consistency warnings > 0"
            else:
                assert int(r["hard_veto_violations"]) == 0
                assert int(r["consistency_warnings"]) == 0
                assert float(r["mean_rank_ic"]) > 0.0, f"{window}/{model_name} RankIC <= 0"

            if window == "Test_2026":
                assert float(r["accuracy_3class"]) > 0.3333, f"Test_2026 {model_name} below random 33.3%"

    # Val_2025 accuracy of upgraded 3-class ensemble and M8 must strictly beat legacy ML_Logistic (31.71%) & M5 (34.57%)
    val_sub = df[df["window"] == "Val_2025"]
    val_lr_acc = float(val_sub[val_sub["model"] == "ML_Logistic"]["accuracy_3class"].iloc[0])
    val_m5_acc = float(val_sub[val_sub["model"] == "M5_PostFix_Rule"]["accuracy_3class"].iloc[0])
    val_ens_acc = float(val_sub[val_sub["model"] == "ML_Ensemble3C_AllFeat"]["accuracy_3class"].iloc[0])
    val_m8_acc = float(val_sub[val_sub["model"] == "M8_Ensemble3C_DebateR2_Veto"]["accuracy_3class"].iloc[0])
    assert val_ens_acc > val_lr_acc and val_ens_acc > val_m5_acc
    assert val_m8_acc > val_lr_acc and val_m8_acc > val_m5_acc
    val_m8_row = val_sub[val_sub["model"] == "M8_Ensemble3C_DebateR2_Veto"].iloc[0]
    assert float(val_m8_row["accuracy_3class"]) >= 0.41, f"Val_2025 M8 Acc3 regressed: {val_m8_row['accuracy_3class']}"
    assert float(val_m8_row["macro_f1"]) >= 0.40, f"Val_2025 M8 Macro-F1 regressed: {val_m8_row['macro_f1']}"
    assert float(val_m8_row["mean_rank_ic"]) >= 0.14, f"Val_2025 M8 RankIC regressed: {val_m8_row['mean_rank_ic']}"

    # Cross-sectional ranking (RankIC) must stay positive on BOTH Val_2025 and held-out Test_2026 for M8
    for window in ("Val_2025", "Test_2026"):
        m8_ic = float(
            df[(df["window"] == window) & (df["model"] == "M8_Ensemble3C_DebateR2_Veto")]["mean_rank_ic"].iloc[0]
        )
        assert m8_ic > 0.05, f"{window} M8 RankIC too low: {m8_ic}"

    # Combined 2-window mean 3-class accuracy must comfortably exceed 33.3% random baseline
    m5_mean_acc = float(df[df["model"] == "M5_PostFix_Rule"]["accuracy_3class"].mean())
    assert m5_mean_acc > 0.35, f"M5_PostFix_Rule mean accuracy too low: {m5_mean_acc}"
