import dash
from dash import dcc, html, register_page, Input, Output, State, callback, ALL, ctx, no_update

register_page(__name__, path='/', name='🧭 분석 도구 선택', title='분석 도구 선택')

# =====================================================================
# 1. 통계 도구 정의
#    - ready: 페이지 구현 여부 (False 이면 '준비 중' 표시)
#    - keywords: '상황 설명으로 찾기'에서 사용하는 매칭 키워드
# =====================================================================
TOOLS = {
    '1-sample-t': {
        'name': '1-Sample t 검정', 'en': '1-Sample t-test', 'icon': '🎯',
        'link': '/1-one-sample-t-test', 'ready': True,
        'summary': '한 그룹의 평균이 목표값(기준값)과 다른지 확인합니다.',
        'when': ['평균 측정값이 스펙 중심값과 같은지 확인할 때', '개선 후 평균이 목표치에 도달했는지 확인할 때'],
        'data': ['숫자 데이터 1열', '비교할 목표값 1개'],
        'note': '데이터가 정규분포를 따른다고 가정합니다. 분석 페이지에서 정규성 검정 결과를 함께 확인할 수 있습니다.',
        'keywords': ['목표값', '목표치', '기준값', '스펙 중심', '중심값', '한 그룹', '1개 그룹', '단일', '1표본'],
        'related': ['1-sample-equiv', 'outlier-test'],
    },
    '2-sample-t': {
        'name': '2-Sample t 검정', 'en': '2-Sample t-test', 'icon': '👬',
        'link': '/2-two-samples-t-test', 'ready': True,
        'summary': '서로 다른 두 그룹의 평균이 다른지 비교합니다.',
        'when': ['A 설비와 B 설비의 평균 특성을 비교할 때', '기존 자재와 신규 자재의 평균을 비교할 때'],
        'data': ['그룹별 숫자 데이터 2열 (두 그룹의 개수는 달라도 됨)'],
        'note': '각 그룹의 정규성과 등분산성(Levene 검정)을 자동 진단하여 Student/Welch t-검정을 선택하며, 비모수 Mann-Whitney U 검정 참고치도 함께 제공합니다.',
        'keywords': ['두 그룹', '2개 그룹', '두 설비', '두 조건', '두 자재', 'a/b', 'a,b', 'a와 b', 'vs', '독립', '2표본'],
        'related': ['equivalence', 'ks-test', 'paired-t'],
    },
    'paired-t': {
        'name': 'Paired t 검정', 'en': 'Paired t-test', 'icon': '🔄',
        'link': '/3-paired-samples-t-test', 'ready': True,
        'summary': '같은 대상을 두 번 측정한 데이터(전/후)의 평균 차이가 0인지 확인합니다.',
        'when': ['같은 샘플의 공정 전/후 측정값을 비교할 때', '같은 시료를 두 측정 방법으로 측정한 값을 비교할 때'],
        'data': ['짝이 맞는 숫자 데이터 2열 (개수 동일, 같은 행 = 같은 대상)'],
        'note': '두 측정값의 "차이"가 정규분포를 따른다고 가정합니다. 짝이 맞지 않으면 2-Sample t 검정을 사용하세요.',
        'keywords': ['전후', '전/후', '전과 후', 'before', 'after', '대응', '짝', '같은 샘플', '같은 시료', '동일 시료',
                     '동일 샘플', '같은 웨이퍼', 'paired'],
        'related': ['2-sample-t'],
    },
    'ks-test': {
        'name': '2-Sample KS 검정', 'en': 'Two-sample Kolmogorov-Smirnov test', 'icon': '〰️',
        'link': '/4-two-samples-ks-test', 'ready': True,
        'summary': '두 그룹 데이터의 분포 모양 전체(위치·산포·형태)가 같은지 비교합니다.',
        'when': ['평균뿐 아니라 산포와 분포 모양까지 같은지 확인할 때', '정규분포를 따르지 않는 데이터를 비교할 때'],
        'data': ['그룹별 숫자 데이터 2열'],
        'note': '정규성 가정이 필요 없는 비모수 검정입니다. 대신 평균 차이만 볼 때는 t 검정보다 검출력이 낮을 수 있습니다.',
        'keywords': ['분포', '모양', '형태', '비모수', '정규 아님', '정규분포가 아', 'ks', '콜모고로프'],
        'related': ['2-sample-t'],
    },
    '1-sample-equiv': {
        'name': '1-Sample 동등성 검정', 'en': '1-Sample Equivalence Test (TOST)', 'icon': '🎯',
        'link': '/1-4-one-sample-equivalence-test', 'ready': True,
        'summary': '한 그룹의 평균이 "목표값 ± 허용범위" 안에 있음을 통계적으로 증명합니다.',
        'when': ['평균이 목표치와 실질적으로 같다는 것을 보여야 할 때', '허용 오차 범위 안에 들어온다는 근거가 필요할 때'],
        'data': ['숫자 데이터 1열', '목표값', '허용 범위 (하한 / 상한)'],
        'note': '"차이가 유의하지 않다"는 것은 "같다"는 증거가 아닙니다. 같음을 증명하려면 동등성 검정을 사용하세요.',
        'keywords': ['동등', '같음을', '같다는', '허용', '오차범위', '오차 범위', '증명', 'tost', '목표값', '목표치'],
        'related': ['1-sample-t'],
    },
    'equivalence': {
        'name': '2-Sample 동등성 검정', 'en': '2-Sample Equivalence Test (TOST)', 'icon': '🤝',
        'link': '/2-2-two-samples-equivalence-test', 'ready': True,
        'summary': '두 그룹의 평균 차이가 허용 범위 안에 있음(동등함)을 증명합니다.',
        'when': ['신규 자재가 기존 자재와 동등함을 증명할 때', '설비 이관·변경점 적용 후 동등성을 확인할 때'],
        'data': ['그룹별 숫자 데이터 2열', '허용 가능한 차이 범위 (하한 / 상한)'],
        'note': '허용 범위는 데이터를 보기 전에 기술적 근거로 미리 정해야 합니다. 표본 크기 계산(검정력) 기능도 제공됩니다.',
        'keywords': ['동등', '같음을', '같다는', '대체', '이관', '변경점', '신규', '기존', '허용', 'tost', '증명'],
        'related': ['2-sample-t', '1-sample-equiv'],
    },
    'outlier-test': {
        'name': '이상점 검정 (Grubbs)', 'en': "Grubbs' Outlier Test", 'icon': '🚨',
        'link': '/1-3-outlier-test', 'ready': True,
        'summary': '데이터 중 다른 값들과 동떨어진 이상점(특이치)이 있는지 통계적으로 찾습니다.',
        'when': ['본 분석 전에 튀는 값이 있는지 점검할 때', '측정 오류가 의심되는 데이터를 선별할 때'],
        'data': ['숫자 데이터 1열 (3개 이상)'],
        'note': 'Grubbs 검정은 정규분포를 가정합니다. 이상점은 원인을 확인한 뒤 제외 여부를 결정하세요.',
        'keywords': ['이상점', '이상치', '특이치', '튀는', '튀어', 'outlier', 'grubbs', '측정 오류', '동떨어진'],
        'related': ['1-sample-t'],
    },
    'capability': {
        'name': '공정능력 분석', 'en': 'Normal Capability Analysis', 'icon': '🏭',
        'link': '/7-capability-analysis', 'ready': True,
        'summary': '공정이 규격(LSL/USL)을 얼마나 안정적으로 만족하는지 Cp·Cpk·Pp·Ppk로 평가합니다.',
        'when': ['양산 공정의 규격 만족 수준을 평가할 때', '예상 불량률(PPM)을 산출할 때'],
        'data': ['숫자 데이터 1열 (30개 이상 권장)', '규격 하한(LSL) / 상한(USL)', '(선택) 목표값, 부분군 크기'],
        'note': '정규분포와 공정 안정 상태를 가정합니다. 이상점이 있다면 먼저 확인하는 것이 좋습니다.',
        'keywords': ['공정능력', '공정 능력', 'cpk', 'cp', 'ppk', '규격', '불량률', 'ppm', 'lsl', 'usl', '스펙'],
        'related': ['outlier-test'],
    },
    'anova': {
        'name': '일원 분산분석 (ANOVA)', 'en': 'One-way ANOVA', 'icon': '📊',
        'link': '/anova', 'ready': True,
        'summary': '세 개 이상 그룹의 평균이 모두 같은지 한 번에 비교합니다.',
        'when': ['설비 3대 이상의 평균을 비교할 때', '여러 조건(레시피)의 평균을 비교할 때'],
        'data': ['그룹별 숫자 데이터 3열 이상'],
        'note': 't 검정을 여러 번 반복하면 오판정 확률이 커지므로 3개 이상 그룹은 ANOVA를 사용합니다.',
        'keywords': ['3개', '세 개', '3대', '여러 그룹', '여러 조건', '다수', 'anova', '분산분석'],
        'related': ['2-sample-t'],
    },
    'msa': {
        'name': '측정 시스템 분석 (Gage R&R)', 'en': 'Measurement System Analysis', 'icon': '📏',
        'link': '/msa', 'ready': True,
        'summary': '측정기·측정자에 의한 오차(반복성·재현성)가 얼마나 되는지 평가합니다.',
        'when': ['새 계측기를 도입했을 때', '측정자에 따라 결과가 다르게 나올 때'],
        'data': ['부품 × 측정자 × 반복 측정 데이터'],
        'note': '측정 오차가 크면 다른 모든 분석 결과의 신뢰도가 떨어집니다.',
        'keywords': ['계측기', '측정기', '측정 시스템', 'msa', 'gage', 'r&r', '반복성', '재현성', '측정자'],
        'related': [],
    },
    'regression': {
        'name': '상관·회귀 분석', 'en': 'Correlation & Regression', 'icon': '📈',
        'link': '/regression', 'ready': True,
        'summary': 'X의 변화에 따라 Y가 어떻게 변하는지 관계식을 구하고 예측합니다.',
        'when': ['공정 조건과 품질 특성의 관계를 알고 싶을 때', 'X 값으로 Y 값을 예측하고 싶을 때'],
        'data': ['X, Y 숫자 데이터 (같은 행 = 같은 관측)'],
        'note': '상관관계가 있다고 해서 인과관계가 있는 것은 아닙니다.',
        'keywords': ['상관', '회귀', '관계', '영향', '예측', '관계식'],
        'related': ['doe'],
    },
    'doe': {
        'name': 'DOE ① 실험 설계 마법사', 'en': 'DOE Design Wizard (CSV export)', 'icon': '🧪',
        'link': '/doe-design', 'ready': True,
        'summary': '객관식 질문(목적·인자·예산·설계방식)에 답하면 부분요인·완전요인·반응표면(CCD/Box-Behnken)·라틴 하이퍼큐브 등 최적 실험 계획표(CSV)와 절차 설명서를 만듭니다.',
        'when': ['바꿔볼 공정 조건이 여러 개인데 몇 번 어떻게 실험할지 막막할 때', '최소한의 실험으로 핵심 원인 조건을 찾거나 최적점을 탐색하고 싶을 때'],
        'data': ['공정 조건 이름과 낮은 값/높은 값', '실험 가능한 최대 횟수 (질문에 객관식으로 응답)'],
        'note': '실험 계획표(CSV), 실험 진행 단계 설명서, 검출력·교락 진단을 함께 제공합니다. 실험 후에는 DOE ② 결과 분석으로 이어집니다.',
        'keywords': ['실험', 'doe', '실험설계', '인자', '조건 설계', '실험표', '완전요인', '부분요인', '스크리닝', '반응표면', '실험 계획', '직교배열'],
        'related': ['doe-analysis', 'regression'],
    },
    'doe-analysis': {
        'name': 'DOE ② 실험 결과 분석 & 최적화', 'en': 'DOE Result Analysis', 'icon': '📊',
        'link': '/doe-analysis', 'ready': True,
        'summary': '실험 후 결과(Y)가 채워진 CSV를 올리면 주효과·교호작용·곡선 효과를 분석하고 최적 설비 세팅값을 찾습니다.',
        'when': ['DOE ①에서 만든 계획표로 실험을 마치고 결과를 분석할 때', '이미 실험한 데이터에서 중요한 인자와 최적 조건을 찾고 싶을 때'],
        'data': ['인자 열 2~8개 + 결과값 Y 열 (CSV/XLSX)'],
        'note': 'DOE ①에서 받은 CSV를 그대로 올리면 순서·블록 등 보조 열은 자동으로 제외되며, 포화 설계(오차 자유도 0)는 Lenth 반정규도로 자동 분석합니다.',
        'keywords': ['실험 분석', 'doe 분석', '주효과', '교호작용', '최적 조건', '반응표면 분석', '실험 결과'],
        'related': ['doe', 'regression', 'anova'],
    },
    'spc': {
        'name': 'SPC 관리도 (I-MR / X̄-R)', 'en': 'SPC Control Charts', 'icon': '📉',
        'link': '/spc', 'ready': True,
        'summary': '시계열 공정 데이터의 중심과 산포가 안정 상태(In-Control)인지 모니터링하고 특수 원인을 탐지합니다.',
        'when': ['공정이 시간 흐름에 따라 안정적인지 확인할 때', '갑작스러운 이상점이나 추세(Nelson Rules)를 탐지할 때'],
        'data': ['시간 순서대로 수집된 숫자 데이터 1열', '부분군 크기 (m=1: I-MR, m≥2: X̄-R / X̄-S)'],
        'note': '공정능력(Cpk) 분석 전에 관리도로 공정이 안정 상태인지 먼저 확인하는 것이 원칙입니다.',
        'keywords': ['관리도', 'spc', 'imr', 'i-mr', 'xbar', 'ucl', 'lcl', '안정성', '시계열', '모니터링', 'nelson'],
        'related': ['capability', 'outlier-test'],
    },
    'variance-test': {
        'name': '분산(산포) 비교 검정', 'en': 'Test for Equal Variances', 'icon': '📐',
        'link': '/variance-test', 'ready': True,
        'summary': '두 개 이상 그룹의 산포(표준편차·분산)가 서로 같은지, 또는 개선 후 산포가 줄었는지 검정합니다.',
        'when': ['개선 후 공정 산포(흔들림)가 줄어들었는지 검증할 때', '두 설비의 정밀도(표준편차)를 비교할 때'],
        'data': ['그룹별 숫자 데이터 2~4열'],
        'note': 'F-검정, Bartlett 검정(정규분포 가정) 및 Levene 검정(비정규 강건 검정)을 동시에 제공합니다.',
        'keywords': ['분산', '산포', '표준편차', '흔들림', '등분산', 'f검정', 'levene', 'bartlett', '정밀도'],
        'related': ['2-sample-t', 'anova'],
    },
    'proportion-test': {
        'name': '불량률(비율)·카이제곱 검정', 'en': '1P / 2P / Chi-Square Test', 'icon': '🧮',
        'link': '/proportion-test', 'ready': True,
        'summary': '합격/불량 건수 같은 계수형 데이터의 불량률(비율)이 목표치 또는 그룹 간에 차이가 있는지 검정합니다.',
        'when': ['A 라인과 B 라인의 불량률(%)을 비교할 때', '샘플 검사 불량 건수가 목표 불량률 이하인지 검정할 때'],
        'data': ['사건(불량) 발생 건수 X와 전체 검사 건수 N'],
        'note': '불량 건수가 적을 때도 정확한 Fisher 정확 검정(Exact Test)과 카이제곱(χ²) 검정을 함께 제공합니다.',
        'keywords': ['불량률', '비율', '수율', '모비율', '카이제곱', '건수', '양품', '불량품', 'fisher', '교차표'],
        'related': ['capability'],
    },
    'automl': {
        'name': 'AutoML 통합 분석 (9단계 마법사)', 'en': '9-Step Guided AutoML Wizard', 'icon': '🤖',
        'link': '/automl', 'ready': True,
        'summary': '데이터 불러오기·전체 데이터 요약(info/결측/describe)·개별 탐색(EDA)·목표 설정·데이터 정리·AI 모델 학습·모델 선택 및 튜닝·성능 그래프 확인·새 데이터 예측까지 9단계 질문과 그래프로 쉽게 진행합니다.',
        'when': ['변수가 많고 관계가 복잡해 단순 회귀로 설명이 어려울 때', '단계별로 그래프를 보며 예측 AI 모델을 만들고 핵심 원인을 찾고 싶을 때'],
        'data': ['다변수 데이터 표 (CSV/Excel 업로드, 복사·붙여넣기, 내장 샘플)'],
        'note': '정답 유출(누수) 자동 제외, LightGBM/XGBoost/CatBoost/sklearn 실엔진 비교 및 CV 기준 튜닝, 학습 곡선·혼동행렬·ROC·잔차 그래프와 보고서 다운로드를 지원합니다.',
        'keywords': ['automl', '머신러닝', 'ai', '인공지능', '예측', '분류', '회귀', '앙상블', '튜닝', '중요도', 'autogluon'],
        'related': ['regression', 'doe', 'automl-experiments', 'automl-predict'],
    },
    'automl-experiments': {
        'name': 'AutoML 실험 이력 · 모델 비교', 'en': 'Experiment Registry & Paired Comparison', 'icon': '🗂️',
        'link': '/automl/experiments', 'ready': True,
        'summary': '저장된 AutoML 실험 이력을 조회하고 두 모델의 성능을 대응 검정(Paired t / Wilcoxon / McNemar)으로 통계적으로 비교합니다.',
        'when': ['과거에 학습한 여러 AutoML 실험 기록과 지표를 한눈에 비교할 때', '두 모델 간 성능 차이가 통계적으로 유의한지 검정하고 싶을 때'],
        'data': ['AutoML 통합 분석에서 저장된 실험 기록(SQLite 레지스트리)'],
        'note': '동일 데이터·동일 문제유형 실험끼리 정밀 대응 비교를 지원하며, 불필요한 과거 실험 정리도 가능합니다.',
        'keywords': ['실험이력', '레지스트리', '모델비교', '이력', '기록', 'automl 비교', 'experiments'],
        'related': ['automl', 'automl-predict'],
    },
    'automl-predict': {
        'name': 'AutoML 공정 역설계 · 시뮬레이터', 'en': 'What-If Simulator & Inverse Optimization', 'icon': '🎯',
        'link': '/automl/predict', 'ready': True,
        'summary': '학습된 AutoML 모델을 활용하여 공정 조건 변화에 따른 품질을 실시간 시뮬레이션하고, 목표 Cpk를 달성하는 최적 레시피를 역설계합니다.',
        'when': ['학습된 AI 모델로 최적 공정 조건(온도·압력 등)을 역추적하고 싶을 때', '최적 조건 주변에서 확인 실험계획법(DOE)을 연계 설계할 때'],
        'data': ['AutoML 통합 분석에서 학습 완료된 실험 모델 선택'],
        'note': '몬테카를로 시뮬레이션 기반 예상 Cpk 산출 및 실험계획법(DOE) 원클릭 인자 전달을 지원합니다.',
        'keywords': ['역설계', '최적화', '시뮬레이션', 'what-if', '레시피', '배치예측', '예상cpk'],
        'related': ['automl', 'automl-evaluate', 'doe', 'capability'],
    },
    'automl-evaluate': {
        'name': 'AutoML 모델 불러오기 · Test 평가', 'en': 'Saved Model Inspector & External Test Evaluation', 'icon': '🧪',
        'link': '/automl/evaluate', 'ready': True,
        'summary': '저장해 둔 모델(.pkl) 또는 과거 실험 모델을 다시 불러와 내부 모델 종류·전체 파라미터와 순수 scikit-learn 재현 코드를 확인하고, 별도의 외부 Test Data를 독립 평가합니다.',
        'when': ['저장한 모델(.pkl)에 새로운 현장 Test Data를 넣어 성능을 따로 검증하고 싶을 때', 'AutoML 모델의 알고리즘·파라미터를 확인해 순수 sklearn 코드로 직접 구현해 보고 싶을 때'],
        'data': ['저장된 AutoML 모델(.pkl) 또는 실험 목록 + 별도 외부 Test Data (CSV/Excel)'],
        'note': '학습 범위 외삽·미지 범주 드리프트 진단, 회귀/분류 3종 평가 그래프, 내부 모델 일괄 비교, 순수 sklearn 코드 자동 생성 및 HTML/CSV 보고서 다운로드를 지원합니다.',
        'keywords': ['모델불러오기', 'pkl', '테스트평가', '외부평가', '파라미터', 'sklearn', '재현코드', '드리프트', 'evaluate'],
        'related': ['automl', 'automl-experiments', 'automl-predict'],
    },
}

# =====================================================================
# 2. 질문 가이드(결정 트리) 정의
#    - options[].to : 다음 질문 노드 ID 또는 TOOLS 의 도구 ID
# =====================================================================
NODES = {
    'start': {
        'question': '무엇을 알고 싶으신가요?',
        'help': '분석 목적에 가장 가까운 항목을 선택하세요.',
        'tip': '잘 모르겠다면 상단의 "상황 설명으로 찾기" 탭에서 하고 싶은 분석을 문장으로 입력해 보세요.',
        'options': [
            {'to': 'diff', 'icon': '🔍', 'label': '차이가 있는지 확인',
             'desc': '그룹 간, 또는 목표값과 평균이 다른지 검정합니다.', 'example': '개선 전/후 두께가 달라졌을까?'},
            {'to': 'equiv', 'icon': '🤝', 'label': '차이가 없음(동등)을 증명',
             'desc': '허용 범위 안에서 "같다"는 것을 입증합니다.', 'example': '신규 자재가 기존 자재와 동등한가?'},
            {'to': 'quality', 'icon': '🏭', 'label': '공정·측정 품질 평가',
             'desc': '규격 만족 능력이나 측정기 신뢰성을 평가합니다.', 'example': '이 공정의 Cpk는 얼마일까?'},
            {'to': 'outlier-test', 'icon': '🚨', 'label': '튀는 데이터(이상점) 찾기',
             'desc': '다른 값들과 동떨어진 데이터를 찾아냅니다.', 'example': '측정 오류로 보이는 값이 있을까?'},
            {'to': 'relation', 'icon': '📈', 'label': '관계·최적 조건 찾기',
             'desc': '변수 간 영향을 분석하거나 실험을 설계합니다.', 'example': '온도가 오르면 두께가 얼마나 변할까?'},
        ],
    },
    'diff': {
        'question': '어떤 값의 차이를 비교하나요?',
        'help': '"그룹"은 비교하려는 데이터 묶음(설비, 조건, 자재, 시점 등)을 말합니다.',
        'options': [
            {'to': '1-sample-t', 'icon': '🎯', 'label': '1개 그룹 평균 ↔ 목표값',
             'desc': '한 그룹의 평균을 정해진 기준값과 비교합니다.', 'example': '평균 두께가 목표 100㎛와 같을까?'},
            {'to': 'diff-2', 'icon': '👥', 'label': '2개 그룹 평균·분포 비교',
             'desc': '두 그룹의 평균 또는 분포를 비교합니다.', 'example': 'A 설비 vs B 설비'},
            {'to': 'anova', 'icon': '📊', 'label': '3개 이상 그룹 평균 비교',
             'desc': '여러 그룹의 평균을 한 번에 비교합니다.', 'example': '설비 1·2·3호기 비교'},
            {'to': 'variance-test', 'icon': '📐', 'label': '그룹 간 산포(표준편차·분산) 비교',
             'desc': '평균이 아닌 데이터의 퍼짐 정도(산포)가 다른지 검정합니다.', 'example': '개선 후 두께 산포가 줄어들었을까?'},
            {'to': 'proportion-test', 'icon': '🧮', 'label': '불량률(비율) · 건수 비교',
             'desc': '양품/불량품 건수로부터 불량률 차이를 검정합니다.', 'example': 'A라인 불량 18/500 vs B라인 6/500'},
        ],
    },
    'diff-2': {
        'question': '두 그룹의 데이터는 어떻게 얻었나요?',
        'help': '같은 대상을 두 번 측정했는지, 서로 다른 대상을 측정했는지에 따라 사용하는 검정이 달라집니다.',
        'tip': '같은 대상을 두 번 측정한 "짝지어진 데이터"는 대상 간 편차가 제거되어 작은 차이도 더 민감하게 찾아낼 수 있습니다.',
        'options': [
            {'to': 'paired-t', 'icon': '🔄', 'label': '같은 대상을 두 번 측정',
             'desc': '전/후 비교, 또는 같은 시료를 두 방법으로 측정한 경우', 'example': '같은 웨이퍼 10장의 공정 전/후 두께'},
            {'to': 'diff-2-ind', 'icon': '👬', 'label': '서로 다른 대상을 측정',
             'desc': '두 그룹의 샘플이 서로 관련 없는 경우', 'example': 'A 설비 생산품 20개 vs B 설비 생산품 25개'},
        ],
    },
    'diff-2-ind': {
        'question': '무엇을 비교하고 싶으신가요?',
        'help': '대부분의 경우 평균 비교를 사용합니다.',
        'tip': '데이터가 정규분포를 따르지 않거나, 평균뿐 아니라 산포·모양까지 비교하고 싶다면 "분포 전체 비교"를 선택하세요.',
        'options': [
            {'to': '2-sample-t', 'icon': '📏', 'label': '평균 비교 (일반적)',
             'desc': '두 그룹의 평균 차이를 검정합니다.', 'example': '두 설비의 평균 두께가 다른가?'},
            {'to': 'ks-test', 'icon': '〰️', 'label': '분포 전체 비교',
             'desc': '위치·산포·형태를 모두 포함해 분포를 비교합니다.', 'example': '두 로트의 분포 형태가 같은가?'},
        ],
    },
    'equiv': {
        'question': '무엇과 동등함을 증명하나요?',
        'help': '동등성 검정은 "허용 가능한 차이 범위"를 미리 정한 뒤, 실제 차이가 그 안에 있음을 증명합니다.',
        'tip': '일반 t 검정에서 "차이가 유의하지 않다(p > 0.05)"는 결과는 "같다"는 증거가 아닙니다. 같음을 보이려면 동등성 검정을 사용하세요.',
        'options': [
            {'to': '1-sample-equiv', 'icon': '🎯', 'label': '목표값과 동등',
             'desc': '한 그룹의 평균이 목표값 ± 허용범위 안에 있는지', 'example': '평균이 100 ± 2㎛ 이내인가?'},
            {'to': 'equivalence', 'icon': '🤝', 'label': '다른 그룹과 동등',
             'desc': '두 그룹의 평균 차이가 허용범위 안에 있는지', 'example': '신규 자재 vs 기존 자재'},
        ],
    },
    'quality': {
        'question': '어떤 품질을 평가하나요?',
        'help': '공정의 시간적 안정성(SPC), 규격 만족 능력(Cpk), 측정기 신뢰성(MSA) 중 선택하세요.',
        'options': [
            {'to': 'spc', 'icon': '📉', 'label': '시간에 따른 공정 안정성 (관리도)',
             'desc': 'I-MR, X̄-R, X̄-S 관리도로 공정 이탈 및 추세를 감시합니다.', 'example': '최근 30로트 측정값이 관리 한계 내에 있는가?'},
            {'to': 'capability', 'icon': '🏭', 'label': '공정이 규격을 잘 만족하는지 (Cpk)',
             'desc': 'Cp, Cpk, Pp, Ppk와 예상 불량률(PPM)을 계산합니다.', 'example': '규격 95~105에 대한 공정능력'},
            {'to': 'msa', 'icon': '📏', 'label': '측정기를 믿을 수 있는지 (Gage R&R)',
             'desc': '반복성·재현성(Gage R&R)을 평가합니다.', 'example': '측정자 3명이 측정한 값의 편차'},
        ],
    },
    'relation': {
        'question': '어떤 분석이 필요하신가요?',
        'help': '이미 수집된 데이터를 분석할지, AI 모델을 학습할지, 실험을 새로 계획할지 선택하세요.',
        'options': [
            {'to': 'regression', 'icon': '📈', 'label': '기존 데이터로 상관·회귀 분석 (1~3차)',
             'desc': 'X와 Y의 Pearson/Spearman 상관관계와 단순·다항(1~3차) 회귀 수식을 구합니다.', 'example': '온도에 따른 두께 변화 곡선 수식'},
            {'to': 'automl', 'icon': '🤖', 'label': '다변수 AI/AutoML 예측 모델 & 핵심 인자 발굴',
             'desc': '비선형 분류·회귀 앙상블 학습, 하이퍼파라미터 튜닝 추천 및 변수 중요도 분석', 'example': '수만 줄 센서 데이터로 불량 예측 및 원인 찾기'},
            {'to': 'automl-experiments', 'icon': '🗂️', 'label': '저장된 AutoML 실험 이력 조회 & 모델 비교',
             'desc': '과거 AutoML 실험 성능을 통계적 대응 검정으로 비교·관리합니다.', 'example': '실험 A 모델과 실험 B 모델 중 어느 쪽이 유의하게 우수한가?'},
            {'to': 'automl-predict', 'icon': '🎯', 'label': '학습된 AI 모델로 최적 공정 레시피 역설계',
             'desc': 'What-If 시뮬레이션 및 목표 Cpk 달성 최적 조건 역추적', 'example': '두께 100nm를 맞추는 최적 온도·압력 조합'},
            {'to': 'doe', 'icon': '🧪', 'label': '실험을 새로 설계 (DOE ① 실험 설계 마법사)',
             'desc': '객관식 질문으로 인자·예산·설계 방식을 정해 최소 실험으로 최적화하고 CSV로 받습니다.', 'example': '온도·압력·시간의 최적 조건 실험표 생성'},
            {'to': 'doe-analysis', 'icon': '📊', 'label': '실험을 마쳤어요 (DOE ② 결과 분석)',
             'desc': '결과가 채워진 CSV를 올려 주효과·교호작용·최적 조건을 분석합니다.', 'example': '수율 데이터에서 핵심 인자와 최적 세팅 찾기'},
        ],
    },
}

# 전체 도구 보기 탭의 분류
CATEGORIES = [
    ('평균 차이 검정', '그룹 간 또는 목표값과의 평균 차이', ['1-sample-t', '2-sample-t', 'paired-t', 'anova']),
    ('동등성 검정', '허용 범위 안에서 같음을 증명', ['1-sample-equiv', 'equivalence']),
    ('분포 · 산포 · 비율 검정', '산포·불량률 비교, 분포 형태 비교 및 특이치 탐지', ['variance-test', 'proportion-test', 'ks-test', 'outlier-test']),
    ('공정 · 측정 품질 (SPC/MSA)', '관리도 모니터링, 규격 만족 능력(Cpk)과 측정 신뢰성', ['spc', 'capability', 'msa']),
    ('관계 · 실험 · 머신러닝(AutoML)', '상관·회귀, 실험계획법(DOE), AutoML 예측·이력 비교 및 공정 역설계', ['regression', 'doe', 'doe-analysis', 'automl', 'automl-experiments', 'automl-predict']),
]

# 상황 설명 예시 문장
EXAMPLES = [
    '공정 변경 전/후 같은 샘플의 두께를 비교하고 싶어요',
    'A, B 두 설비의 평균 저항이 다른지 알고 싶어요',
    '신규 자재가 기존 자재와 동등하다는 걸 증명해야 해요',
    '이 공정의 Cpk와 예상 불량률이 궁금해요',
    '측정값 중에 튀는 값이 있는지 확인하고 싶어요',
]


def _build_tool_paths():
    """각 도구에 도달하는 가이드 경로를 미리 계산합니다."""
    paths = {}

    def dfs(node, path):
        for opt in NODES[node]['options']:
            to = opt['to']
            if to in TOOLS:
                paths.setdefault(to, path + [to])
            elif to in NODES:
                dfs(to, path + [to])

    dfs('start', ['start'])
    return paths


TOOL_PATHS = _build_tool_paths()
READY_COUNT = sum(1 for t in TOOLS.values() if t['ready'])


# =====================================================================
# 3. UI 구성 요소 생성 함수
#    (Bootstrap CDN 접근이 불가한 사내망에서도 동일하게 보이도록
#     assets/tool_selector.css 의 ts- 클래스만 사용합니다.)
# =====================================================================
def ready_badge(tool_id):
    """준비 중인 도구에 배지를 표시합니다."""
    if tool_id in TOOLS and not TOOLS[tool_id]['ready']:
        return html.Span('준비 중', className='ts-badge')
    return None


def alert(children, kind='info'):
    """안내 메시지 박스 (kind: info / warning)"""
    return html.Div(children, className=f'ts-alert {kind}')


def option_label(parent, child):
    """부모 질문에서 선택한 보기의 이름을 찾습니다. (브레드크럼 표시용)"""
    for opt in NODES.get(parent, {}).get('options', []):
        if opt['to'] == child:
            return opt['label']
    return TOOLS.get(child, {}).get('name', child)


def build_breadcrumb(path):
    """선택 경로를 클릭 가능한 칩 형태로 표시합니다."""
    items = []
    for i, node in enumerate(path):
        label = '🏠 처음' if i == 0 else option_label(path[i - 1], node)
        is_last = i == len(path) - 1
        if i > 0:
            items.append(html.Span('›', className='ts-crumb-sep'))
        if is_last:
            items.append(html.Span(label, className='ts-crumb active'))
        else:
            items.append(html.Span(label, id={'type': 'ts-crumb', 'index': i}, n_clicks=0,
                                   className='ts-crumb', title='이 단계로 돌아가기'))
    return html.Div(items, className='ts-breadcrumb')


def option_card(opt):
    """질문의 보기 카드를 생성합니다. 카드 전체가 클릭 영역입니다."""
    to = opt['to']
    footer = None
    if to in TOOLS:
        footer = html.Div([html.Span('추천 도구 · '), html.B(TOOLS[to]['name'])], className='ts-option-tool')
    return html.Div([
        html.Div([html.Span(opt['icon'], className='ts-option-icon'), ready_badge(to)], className='ts-option-top'),
        html.Div(opt['label'], className='ts-option-title'),
        html.Div(opt['desc'], className='ts-option-desc'),
        html.Div(['예) ', opt['example']], className='ts-option-example'),
        footer,
    ], id={'type': 'ts-opt', 'index': to}, n_clicks=0, className='ts-option')


def nav_buttons(step):
    """이전 단계 / 처음부터 버튼을 생성합니다."""
    if step <= 1:
        return None
    return html.Div([
        html.Button('← 이전 단계', id={'type': 'ts-nav', 'index': 'back'}, n_clicks=0, className='ts-btn outline'),
        html.Button('↺ 처음부터', id={'type': 'ts-nav', 'index': 'reset'}, n_clicks=0, className='ts-btn ghost'),
    ], className='ts-nav')


def render_question(node_id, step):
    """질문 단계 화면을 생성합니다."""
    node = NODES[node_id]
    options = node['options']
    cols = 3 if len(options) >= 3 else 2
    return html.Div([
        html.Div(f'STEP {step}', className='ts-step-label'),
        html.H3(node['question'], className='ts-question'),
        html.P(node['help'], className='ts-help'),
        html.Div([html.Span('💡 '), node['tip']], className='ts-tip') if node.get('tip') else None,
        html.Div([option_card(o) for o in options], className=f'ts-grid cols-{cols}'),
        nav_buttons(step),
    ])


def info_box(title, items):
    """결과 화면의 정보 박스를 생성합니다."""
    return html.Div([
        html.Div(title, className='ts-info-title'),
        html.Ul([html.Li(x) for x in items], className='ts-info-list'),
    ], className='ts-info-box')


def render_result(tool_id, step):
    """최종 추천 도구 화면을 생성합니다."""
    tool = TOOLS[tool_id]
    related = [r for r in tool['related'] if r in TOOLS]
    if tool['ready']:
        cta = dcc.Link('이 도구로 분석 시작하기 →', href=tool['link'], className='ts-btn primary lg')
    else:
        cta = html.Div([
            html.Button('준비 중인 기능입니다', disabled=True, className='ts-btn lg'),
            html.Span('아직 구현되지 않은 도구입니다. 아래의 관련 도구를 참고해 주세요.', className='ts-muted'),
        ], className='ts-row')

    return html.Div([
        html.Div('✅ 추천 분석 도구', className='ts-step-label success'),
        html.Div([
            html.Div(tool['icon'], className='ts-result-icon'),
            html.Div([
                html.Div([html.H3(tool['name'], className='ts-result-name'), ready_badge(tool_id)], className='ts-row'),
                html.Div(tool['en'], className='ts-result-en'),
                html.P(tool['summary'], className='ts-result-summary'),
            ]),
        ], className='ts-result-head'),
        html.Div([
            info_box('🧩 이럴 때 사용해요', tool['when']),
            info_box('📋 준비할 데이터', tool['data']),
            info_box('⚠️ 알아두세요', [tool['note']]),
        ], className='ts-grid cols-3'),
        html.Div(cta, className='ts-cta'),
        html.Div([
            html.Div('함께 고려해 볼 도구', className='ts-related-title'),
            html.Div([
                html.Span([TOOLS[r]['icon'], ' ', TOOLS[r]['name']], id={'type': 'ts-jump', 'index': f'rel:{r}'},
                          n_clicks=0, className='ts-chip') for r in related
            ], className='ts-row wrap'),
        ], className='ts-related') if related else None,
        nav_buttons(step),
    ])


def render_guide(path):
    """현재 경로에 맞는 가이드 화면(브레드크럼 + 질문/결과)을 생성합니다."""
    current = path[-1]
    body = render_result(current, len(path)) if current in TOOLS else render_question(current, len(path))
    return [build_breadcrumb(path), body]


def tool_tile(tool_id):
    """전체 도구 보기 탭의 도구 타일을 생성합니다."""
    tool = TOOLS[tool_id]
    tile = html.Div([
        html.Div([html.Span(tool['icon'], className='ts-tile-icon'), ready_badge(tool_id)], className='ts-option-top'),
        html.Div(tool['name'], className='ts-tile-name'),
        html.Div(tool['summary'], className='ts-tile-desc'),
    ], className='ts-tile' + ('' if tool['ready'] else ' disabled'))
    return dcc.Link(tile, href=tool['link'], className='ts-tile-link') if tool['ready'] else tile


def recommend(text):
    """입력 문장과 도구 키워드를 비교해 점수가 높은 순으로 추천합니다."""
    t = (text or '').lower()
    t_ns = t.replace(' ', '')
    results = []
    for tid, tool in TOOLS.items():
        matched = [k for k in tool['keywords'] if k.lower() in t or k.lower().replace(' ', '') in t_ns]
        if matched:
            # 긴 키워드일수록 구체적이므로 가중치를 조금 더 부여
            score = sum(1 + min(len(k), 6) / 6 for k in matched)
            results.append((tid, score, matched))
    results.sort(key=lambda x: (-x[1], not TOOLS[x[0]]['ready']))
    return results[:3]


def render_search_results(text, results):
    """상황 설명 검색 결과를 생성합니다."""
    if not results:
        return alert([
            html.B('알맞은 도구를 찾지 못했어요. '),
            '"전/후", "두 설비", "동등", "Cpk", "튀는 값"처럼 비교 대상이나 목적을 조금 더 구체적으로 적어 주시거나, ',
            '"질문으로 찾기" 탭을 이용해 보세요.',
        ], 'warning')

    cards = []
    for rank, (tid, _, matched) in enumerate(results):
        tool = TOOLS[tid]
        cards.append(html.Div([
            html.Span(tool['icon'], className='ts-tile-icon'),
            html.Div([
                html.Div([
                    html.Span('가장 적합', className='ts-badge primary') if rank == 0 else None,
                    html.B(tool['name'], className='ts-search-name'),
                    ready_badge(tid),
                ], className='ts-row'),
                html.Div(tool['summary'], className='ts-muted'),
                html.Div(['인식된 표현: ', ', '.join(f'"{m}"' for m in matched)], className='ts-search-reason'),
            ], className='ts-grow'),
            html.Div([
                html.Button('자세히 보기', id={'type': 'ts-jump', 'index': f'search:{tid}'}, n_clicks=0,
                            className='ts-btn outline sm'),
                dcc.Link('분석 시작 →', href=tool['link'], className='ts-btn primary sm') if tool['ready'] else None,
            ], className='ts-row'),
        ], className='ts-search-card' + (' best' if rank == 0 else '')))

    return html.Div([html.Div(f'"{text}"에 대한 추천 결과', className='ts-step-label ts-mt'), *cards])


# =====================================================================
# 4. 레이아웃
# =====================================================================
TABS = [('guide', '🧭 질문으로 찾기'), ('search', '🔎 상황 설명으로 찾기'), ('all', '📚 전체 도구 보기')]

search_panel = html.Div([
    html.H3('어떤 분석을 하고 싶으신가요?', className='ts-question'),
    html.P('하고 싶은 분석을 평소 말하듯 적어 주세요. 문장 속 표현을 바탕으로 알맞은 도구를 추천해 드립니다.',
           className='ts-help'),
    html.Div([
        dcc.Input(id='ts-search-input', type='text', n_submit=0, className='ts-input',
                  placeholder="예: 공정 변경 전/후 같은 샘플의 두께를 비교하고 싶어요"),
        html.Button('추천받기', id='ts-search-btn', n_clicks=0, className='ts-btn primary lg'),
    ], className='ts-search-bar'),
    html.Div([
        html.Span('예시 문장', className='ts-muted ts-small'),
        *[html.Span(e, id={'type': 'ts-example', 'index': i}, n_clicks=0, className='ts-chip small')
          for i, e in enumerate(EXAMPLES)],
    ], className='ts-row wrap ts-mt-sm'),
    html.Div(id='ts-search-results'),
], id='ts-panel-search', className='ts-panel')

all_tools_panel = html.Div([
    html.Div([
        html.Div(cat, className='ts-cat-title'),
        html.Div(desc, className='ts-muted ts-small ts-mb'),
        html.Div([tool_tile(t) for t in tools], className='ts-grid cols-4'),
    ], className='ts-cat') for cat, desc, tools in CATEGORIES
], id='ts-panel-all', className='ts-panel')

layout = html.Div([
    dcc.Store(id='ts-path', data=['start'], storage_type='session'),
    dcc.Store(id='ts-active-tab', data='guide'),
    html.Div([
        html.H2('어떤 통계 분석을 해야 할까요?', className='ts-title'),
        html.P('몇 가지 질문에 답하면 데이터와 목적에 맞는 분석 도구를 추천해 드립니다.', className='ts-subtitle'),
        html.Div([
            html.Span(f'사용 가능한 도구 {READY_COUNT}개', className='ts-pill'),
            html.Span(f'준비 중 {len(TOOLS) - READY_COUNT}개', className='ts-pill muted')
            if len(TOOLS) > READY_COUNT else None,
        ], className='ts-row center'),
    ], className='ts-hero'),
    html.Div([
        html.Button(label, id={'type': 'ts-tab', 'index': key}, n_clicks=0, className='ts-tab')
        for key, label in TABS
    ], className='ts-tabs'),
    html.Div(id='ts-guide-area', className='ts-panel'),
    search_panel,
    all_tools_panel,
], className='ts-page')


# =====================================================================
# 5. 콜백
# =====================================================================
def _valid_path(path):
    """세션에 저장된 경로가 올바른지 확인합니다."""
    if not isinstance(path, list) or not path or path[0] != 'start':
        return False
    return all(p in NODES or p in TOOLS for p in path)


@callback(Output('ts-guide-area', 'children'), Input('ts-path', 'data'))
def update_guide(path):
    if not _valid_path(path):
        path = ['start']
    return render_guide(path)


@callback(
    Output({'type': 'ts-tab', 'index': ALL}, 'className'),
    Output('ts-guide-area', 'style'),
    Output('ts-panel-search', 'style'),
    Output('ts-panel-all', 'style'),
    Input('ts-active-tab', 'data'),
)
def switch_tab(active):
    """선택된 탭 버튼을 강조하고 해당 패널만 표시합니다."""
    classes = ['ts-tab active' if key == active else 'ts-tab' for key, _ in TABS]
    show, hide = {'display': 'block'}, {'display': 'none'}
    return (classes,
            show if active == 'guide' else hide,
            show if active == 'search' else hide,
            show if active == 'all' else hide)


@callback(
    Output('ts-path', 'data'),
    Output('ts-active-tab', 'data'),
    Input({'type': 'ts-opt', 'index': ALL}, 'n_clicks'),
    Input({'type': 'ts-crumb', 'index': ALL}, 'n_clicks'),
    Input({'type': 'ts-nav', 'index': ALL}, 'n_clicks'),
    Input({'type': 'ts-jump', 'index': ALL}, 'n_clicks'),
    Input({'type': 'ts-tab', 'index': ALL}, 'n_clicks'),
    State('ts-path', 'data'),
    prevent_initial_call=True,
)
def navigate(_opt, _crumb, _nav, _jump, _tab, path):
    # 컴포넌트가 새로 그려질 때(n_clicks 0/None)는 무시하고 실제 클릭만 처리
    trig = ctx.triggered_id
    if not trig or not ctx.triggered or not ctx.triggered[0]['value']:
        return no_update, no_update
    if not _valid_path(path):
        path = ['start']

    kind, idx = trig['type'], trig['index']
    if kind == 'ts-tab':
        return no_update, idx
    if kind == 'ts-opt':
        new_path = path + [idx]
    elif kind == 'ts-crumb':
        new_path = path[:int(idx) + 1]
    elif kind == 'ts-nav':
        new_path = ['start'] if idx == 'reset' else (path[:-1] or ['start'])
    else:  # ts-jump: 관련 도구 / 검색 결과에서 해당 도구 화면으로 이동
        tool_id = idx.split(':', 1)[-1]
        new_path = TOOL_PATHS.get(tool_id, ['start', tool_id])
    return new_path, 'guide'


@callback(
    Output('ts-search-results', 'children'),
    Output('ts-search-input', 'value'),
    Input('ts-search-btn', 'n_clicks'),
    Input('ts-search-input', 'n_submit'),
    Input({'type': 'ts-example', 'index': ALL}, 'n_clicks'),
    State('ts-search-input', 'value'),
    prevent_initial_call=True,
)
def search_tools(_btn, _submit, _examples, text):
    trig = ctx.triggered_id
    if isinstance(trig, dict):
        # 예시 문장 클릭 시 해당 문장으로 검색
        if not ctx.triggered[0]['value']:
            return no_update, no_update
        text = EXAMPLES[trig['index']]
    if not text or not text.strip():
        return alert('분석하고 싶은 내용을 입력해 주세요.'), no_update
    return render_search_results(text.strip(), recommend(text)), text
