"""
Open Minitab × AutoML 내장 산업용 합성 샘플 데이터 생성기 (sample_data.automl_samples)
- 별도 외부 파일 없이도 즉시 통계 사전진단, 튜닝 Advisor(누수·그룹·불균형·이상점·다중공선성 탐지),
  분류·회귀 학습 및 공정 최적화를 테스트할 수 있는 현실적인 제조 품질 데이터를 생성합니다.
"""
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd


SAMPLE_CATALOG: Dict[str, Dict[str, Any]] = {
    "semi_thickness_reg": {
        "name": "💎 [회귀] 반도체 박막 증착 두께 예측 및 최적 조건 찾기 (1,200행)",
        "problem_type": "regression",
        "target": "박막두께_nm",
        "lsl": 95.0,
        "usl": 105.0,
        "target_val": 100.0,
        "desc": "공정온도·RF파워·챔버압력·가스유량·설비호기로부터 박막 두께(nm)를 예측합니다. (Lot 그룹, 다중공선성, 이상점, 의도적 누수 변수 포함)",
    },
    "injection_defect_bin": {
        "name": "🔩 [이진 분류] 사출 성형 불량 예측 및 핵심 불량 원인 분석 (1,500행 · 불량률 ~8%)",
        "problem_type": "binary",
        "target": "불량여부",
        "lsl": None,
        "usl": None,
        "target_val": None,
        "desc": "금형온도·사출압력·보압시간·냉각시간·수지점도로부터 양품(0)/불량(1)을 분류합니다. (클래스 불균형, 원료배치 그룹, 바코드 ID, 사후 누수 변수 포함)",
    },
    "motor_fault_multi": {
        "name": "⚙️ [다중 분류] 설비 센서 기반 고장 유형 4종 분류 (1,000행)",
        "problem_type": "multiclass",
        "target": "고장유형",
        "lsl": None,
        "usl": None,
        "target_val": None,
        "desc": "베어링온도·진동·전류피크·윤활압력 센서값으로 정상 / 과열마모 / 축정렬불량 / 윤활부족 4가지 상태를 분류합니다.",
    },
}


def generate_sample_dataframe(key: str = "semi_thickness_reg", seed: int = 42) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """선택한 샘플 키에 해당하는 DataFrame과 메타데이터를 반환합니다."""
    rng = np.random.default_rng(seed)
    meta = dict(SAMPLE_CATALOG.get(key, SAMPLE_CATALOG["semi_thickness_reg"]))

    if key == "injection_defect_bin":
        n = 1500
        barcode = [f"BC-{20260000 + i}" for i in range(n)]
        batch = [f"BATCH_{i // 50 + 1:02d}" for i in range(n)]
        timestamps = pd.date_range("2026-10-01 08:00:00", periods=n, freq="15min").strftime("%Y-%m-%d %H:%M")
        line = rng.choice(["Line_A", "Line_B", "Line_C"], size=n, p=[0.45, 0.35, 0.20])

        mold_temp = rng.normal(75.0, 8.0, size=n).round(2)
        inj_press = rng.normal(100.0, 12.0, size=n).round(2)
        hold_time = rng.uniform(3.0, 10.0, size=n).round(2)
        cool_time = rng.normal(22.0, 3.5, size=n).round(2)
        viscosity = rng.normal(320.0, 35.0, size=n).round(1)

        # 비선형 로짓 함수로 불량 확률(~8%) 생성
        z_m = (mold_temp - 75.0) / 8.0
        z_p = (inj_press - 100.0) / 12.0
        z_h = (hold_time - 6.5) / 2.0
        z_v = (viscosity - 320.0) / 35.0
        line_eff = np.where(line == "Line_C", 0.75, 0.0)

        logit = -2.85 - 1.15 * z_p - 0.90 * z_h + 0.75 * (z_m ** 2 - 1.0) + 0.65 * z_v - 0.55 * z_p * z_h + line_eff
        prob = 1.0 / (1.0 + np.exp(-logit))
        defect = (rng.uniform(0.0, 1.0, size=n) < prob).astype(int)

        # 의도적 누수 컬럼 (사후 판정 점수: 타깃과 98% 이상 상관)
        post_leak_code = (defect * 100.0 + rng.normal(0.0, 2.5, size=n)).round(2)

        df = pd.DataFrame({
            "바코드번호": barcode,
            "원료배치": batch,
            "생산시각": timestamps,
            "생산라인": line,
            "금형온도": mold_temp,
            "사출압력": inj_press,
            "보압시간": hold_time,
            "냉각시간": cool_time,
            "수지점도": viscosity,
            "사후검출점수_누수주의": post_leak_code,
            "불량여부": defect,
        })
        return df, meta

    if key == "motor_fault_multi":
        n = 1000
        bearing_temp = rng.normal(68.0, 11.0, size=n).round(2)
        vibration = rng.gamma(shape=3.0, scale=1.2, size=n).round(2)
        current_peak = rng.normal(42.0, 7.5, size=n).round(2)
        lube_press = rng.normal(3.2, 0.6, size=n).round(2)
        run_hours = rng.uniform(50, 2500, size=n).round(0)
        cool_flow = rng.normal(15.0, 2.5, size=n).round(2)

        labels = []
        for i in range(n):
            if bearing_temp[i] > 80.0 and cool_flow[i] < 14.5:
                labels.append("과열마모")
            elif vibration[i] > 5.2 and current_peak[i] > 46.0:
                labels.append("축정렬불량")
            elif lube_press[i] < 2.45:
                labels.append("윤활부족")
            else:
                labels.append("정상")

        df = pd.DataFrame({
            "베어링온도": bearing_temp,
            "주축진동_mm_s": vibration,
            "전류피크_A": current_peak,
            "윤활압력_bar": lube_press,
            "누적가동시간": run_hours,
            "냉각유량_LPM": cool_flow,
            "고장유형": labels,
        })
        return df, meta

    # 기본: semi_thickness_reg (반도체 박막 두께 회귀)
    n = 1200
    wafer_id = [f"WAF-{10000 + i}" for i in range(n)]
    lot_id = [f"LOT_{i // 40 + 1:02d}" for i in range(n)]
    timestamps = pd.date_range("2026-10-10 09:00:00", periods=n, freq="20min").strftime("%Y-%m-%d %H:%M")
    chamber = rng.choice(["Chamber_1", "Chamber_2", "Chamber_3"], size=n, p=[0.4, 0.4, 0.2])

    temp = rng.uniform(160.0, 210.0, size=n).round(2)
    # 다중공선성 변수 (공정온도와 상관계수 > 0.95)
    bottom_heater = (temp * 0.95 + rng.normal(8.0, 1.8, size=n)).round(2)
    pressure = rng.uniform(1.8, 4.2, size=n).round(3)
    rf_power = rng.uniform(120.0, 240.0, size=n).round(1)
    gas_flow = rng.normal(80.0, 10.0, size=n).round(2)
    dep_time = rng.uniform(12.0, 24.0, size=n).round(2)

    # 시간 순서에 따른 약한 공정 드리프트 + 비선형·교호작용 반응식 (최적 두께 100nm 근처)
    z_t = (temp - 185.0) / 15.0
    z_p = (pressure - 3.0) / 0.7
    z_rf = (rf_power - 180.0) / 35.0
    z_tm = (dep_time - 18.0) / 3.5
    drift = np.linspace(0.0, 1.4, n)
    ch_offset = np.where(chamber == "Chamber_3", -1.2, 0.0)

    thickness = (
        99.8
        + 2.85 * z_t
        + 1.95 * z_rf
        + 1.35 * z_tm
        - 0.90 * z_p
        + 1.15 * z_t * z_rf
        - 1.45 * (z_t ** 2)
        + drift
        + ch_offset
        + rng.normal(0.0, 0.65, size=n)
    )
    # 의도적 Grubbs 이상점 4건 삽입
    outlier_idx = [55, 310, 740, 1050]
    thickness[outlier_idx] += np.array([9.5, -10.2, 11.0, -9.8])
    thickness = thickness.round(3)

    # 의도적 데이터 누수 컬럼 (사후 계측 보정치: 타깃과 0.99 상관)
    leak_col = (thickness * 1.02 + rng.normal(0.0, 0.15, size=n)).round(3)

    df = pd.DataFrame({
        "웨이퍼ID": wafer_id,
        "Lot_번호": lot_id,
        "작업일시": timestamps,
        "설비호기": chamber,
        "공정온도": temp,
        "하부히터온도": bottom_heater,
        "챔버압력": pressure,
        "RF파워": rf_power,
        "가스유량": gas_flow,
        "증착시간": dep_time,
        "사후계측점수_누수주의": leak_col,
        "박막두께_nm": thickness,
    })
    return df, meta


# 하위 호환 별칭
load_automl_sample = generate_sample_dataframe

