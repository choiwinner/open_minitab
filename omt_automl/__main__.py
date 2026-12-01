# -*- coding: utf-8 -*-
"""
AutoML 단독 CLI 실행 엔트리포인트 (python -m omt_automl)
사용 예시:
  python -m omt_automl --sample semi_thickness_reg --device auto
  python -m omt_automl --data my_data.csv --target 불량여부 --device gpu
"""

import argparse
import os
import sys
import pandas as pd

from sample_data.automl_samples import generate_sample_dataframe
from omt_automl.schemas import ExperimentConfig
from omt_automl.stat_diagnosis import profile_and_diagnose_dataframe
from omt_automl.registry import run_and_register_experiment
from omt_automl.reporting import build_markdown_summary, generate_korean_narrative


def main() -> None:
    parser = argparse.ArgumentParser(description="Open Minitab × AutoML 단독 실행 CLI")
    parser.add_argument("--sample", type=str, default="semi_thickness_reg", help="내장 샘플 키 (semi_thickness_reg, injection_defect_bin, motor_fault_multi)")
    parser.add_argument("--data", type=str, default="", help="외부 CSV/Excel 파일 경로")
    parser.add_argument("--target", type=str, default="", help="예측 타깃 컬럼명")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "gpu", "cpu"], help="연산 장치 선택 (auto/gpu/cpu)")
    parser.add_argument("--presets", type=str, default="high_quality", help="AutoML 프리셋")
    args = parser.parse_args()

    if args.data and os.path.exists(args.data):
        if args.data.lower().endswith((".xls", ".xlsx")):
            df = pd.read_excel(args.data)
        else:
            df = pd.read_csv(args.data)
        target_col = args.target or str(df.columns[-1])
        lsl, usl = None, None
    else:
        df, meta = generate_sample_dataframe(args.sample)
        target_col = args.target or meta["target"]
        lsl, usl = meta.get("lsl"), meta.get("usl")

    diag = profile_and_diagnose_dataframe(df, target_col=target_col, lsl=lsl, usl=usl)
    cfg = ExperimentConfig(
        exp_name=f"CLI_{target_col}",
        target=target_col,
        problem_type=diag["problem_type"],
        eval_metric="r2" if diag["problem_type"] == "regression" else ("roc_auc" if diag["problem_type"] == "binary" else "accuracy"),
        presets=args.presets,
        ignore_columns=diag.get("leakage_suspects", []),
        device_preference=args.device,
        lsl=lsl,
        usl=usl,
    )
    exp_id, summary, _ = run_and_register_experiment(df, cfg, diag)
    narr = generate_korean_narrative(diag, summary)
    md = build_markdown_summary(diag, summary, narr)
    print(f"[실험 완료] ID: {exp_id}")
    print(md)


if __name__ == "__main__":
    main()
