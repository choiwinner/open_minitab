# 🔍 Open Minitab × AutoML 전체 기능 및 AutoML 집중 심층 감사 보고서

> [!IMPORTANT]
> 본 보고서는 `c:\python\open_minitab` 전체 소스 코드(40개 파이썬 파일, 20개 Dash 페이지, 117개 콜백, CSS/설정 파일) 정적 분석과 `.venv` 런타임 실행 검증(회귀·이진분류·다중분류·엣지케이스·통계 수치 재현)을 바탕으로 작성되었습니다.

---

## 1. 종합 진단 요약 (Executive Summary)

### 잘 구현된 강점
- **기획·UX 완성도**: 8단계 AutoML 위저드 흐름([20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py)), 쉬운 한국어 가이드, 19종 Plotly 시각화, 다크/라이트 테마 시스템([theme.css](file:///c:/python/open_minitab/assets/theme.css)), AutoML → DOE 핵심 인자 핸드오프 설계가 매우 체계적입니다.
- **검증된 핵심 품질·설계 수학**: [doe_design.py](file:///c:/python/open_minitab/omt_stats/doe_design.py)의 Plackett-Burman 직교행렬, 부분요인 해상도, CCD/Box-Behnken, [8_MSA_Gage_RnR.py](file:///c:/python/open_minitab/pages/8_MSA_Gage_RnR.py)의 AIAG 4판 분산성분 공식, [11_SPC_Control_Chart.py](file:///c:/python/open_minitab/pages/11_SPC_Control_Chart.py)의 관리한계선 상수표는 표준과 일치합니다.
- **라우팅 정합성**: 20개 등록 페이지와 [app.py](file:///c:/python/open_minitab/app.py)의 `NAV_GROUPS` 20개 메뉴가 1:1 일치하며, 117개 Dash 콜백이 충돌 없이 로드됩니다.

### 반드시 개선해야 할 핵심 판정 (특히 AutoML)
> [!CAUTION]
> **AutoML은 UI·워크플로우 껍데기는 매우 잘 짜여 있으나, 핵심 학습 엔진은 현재 '프로토타입 모사 구현' 단계입니다.**
> 리더보드에는 `LightGBM`, `XGBoost`, `CatBoost`, `RandomForest`, `NeuralNetTorch`로 표시되지만, 실제로는 **AutoGluon은 물론 해당 ML 라이브러리 중 어떤 것도 설치·실행되지 않으며**, 모든 모델이 순수 NumPy 기반의 단일 근사기(`FastTreeStumpEnsemble`)로 돌아가고 있습니다.

| 영역 | Critical (치명) | High (높음) | Medium (보통) | Low (낮음) |
| :--- | :---: | :---: | :---: | :---: |
| **AutoML 백엔드·ML 방법론** | 4건 | 8건 | 5건 | 3건 |
| **AutoML UI·성능·보안·연동** | 3건 | 5건 | 4건 | 2건 |
| **통계·품질(SPC/MSA/Cpk)·DOE·공통 UI** | 5건 | 12건 | 8건 | 2건 |

---

## 2. 파트 1 — AutoML 집중 심층 검토

### 🔴 치명적 (Critical)

#### A-C1. AutoGluon 미실행 및 7종 ML 모델의 단일 유사-Ridge 힌지 모델 위장 구현
- **위치**: [engine_runner.py](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L133-L285), [L415-L425](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L415-L425), [L472-L482](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L472-L482), [L778-L783](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L778-L783)
- **현상 및 확인 근거**:
  1. `.venv` 패키지 점검 결과 `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `autogluon.tabular`, `torch`, `optuna`, `fastapi`, `pyarrow`가 모두 미설치 상태입니다.
  2. `autogluon.tabular`를 추후 설치하더라도 `engine_runner.py:L778-L780`은 import 가능 여부만 체크해 `backend_label` 문자열만 바꿀 뿐 **`TabularPredictor`를 단 한 줄도 호출하지 않습니다.**
  3. `LR`/`KNN`을 제외한 모든 모델(`GBM`, `XGB`, `CAT`, `RF`, `XT`, `NN_TORCH`, `FASTAI`)이 동일한 `FastTreeStumpEnsemble`(피처별 랜덤 1개 분위수 힌지·스텝 기저 + 첫 2개 열 곱 + L2 최소제곱)으로 학습됩니다. `advisor`가 제안한 `num_leaves`, `max_depth`, `dropout_prob` 등은 무시되며 `n_estimators`는 최대 `28`로 강제 제한됩니다.
  4. **분류 수학적 결함**: 이진/다중 분류도 Cross-Entropy(Log-Loss)가 아니라 0/1 원핫 타깃에 대한 MSE 최소제곱(Linear Probability Model)을 풀고, 다중분류는 이미 `[0, 1]` 범위인 출력에 `softmax`를 한 번 더 씌워 예측 확률을 왜곡합니다(예: 완벽한 `[1, 0, 0]`이 `[0.576, 0.212, 0.212]`로 압축).
- **개선 방안**:
  - `BaseAutoMLBackend` 전략 패턴을 도입하여 **(1) 실제 `AutoGluonBackend` (`TabularPredictor`)**, **(2) 상업용 오픈소스 실구현 폴백(`scikit-learn` + `lightgbm` + `xgboost` + `catboost`)**으로 교체하세요.
  - 실행된 실제 알고리즘명을 그대로 표기하고, 분류 모델은 반드시 Log-Loss 기반 확률 추정기로 전환하세요.

#### A-C2. 교차검증(CV) 전 전처리 적합 및 Group/Time/Stratified 분할 무시로 인한 다중 Data Leakage
- **위치**: [engine_runner.py](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L563-L581), [L604-L608](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L604-L608), [L1083-L1085](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L1083-L1085), [L1190-L1196](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L1190-L1196), [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L1252-L1260), [L1871-L1880](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L1871-L1880)
- **현상**:
  1. **전처리 Leakage**: K-Fold 분할 전에 전체 `train_df`에 `TabularPreprocessor.fit`을 수행해 통계량·범주 목록이 검증 fold에 유출됩니다.
  2. **CV 분할 무시**: Hold-out은 `group`/`time`/`stratified`로 나눠 놓고, 정작 Train 내부 K-Fold(`L607-L608`)는 무조건 무작위 분할(`rng.permutation`)을 수행합니다. Lot/배치 중복 유출 및 시계열 Look-ahead Bias가 발생합니다.
  3. **3단계 → 5단계 점프 시 정답 유출 열 미제외 버그**: [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L1255)에서 4단계를 거치지 않고 상단 스텝 버튼으로 5단계에 진입할 수 있는데, 이때 `clean_store`가 비어 `raw_store`를 쓰면서 **3단계에서 탐지한 정답 유출(Leakage) 열과 ID 열을 제외하지 않고 그대로 학습에 투입**합니다.
- **개선 방안**: Fold 내부 `Pipeline` 전처리, `GroupKFold`/`TimeSeriesSplit`/`StratifiedKFold` 연동, 그리고 5단계 학습 진입 시 `clean_store` 부재면 `diag` 기반 `auto_drop` 및 분할 설정을 강제 적용하세요.

#### A-C3. 이진 분류 양성 클래스 사전순 역전 및 다중 분류 역설계(`optimization.py`) 로직 오류
- **위치**: [engine_runner.py](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L563-L567), [optimization.py](file:///c:/python/open_minitab/omt_automl/optimization.py#L71-L78), [L167-L210](file:///c:/python/open_minitab/omt_automl/optimization.py#L167-L210), [L241-L247](file:///c:/python/open_minitab/omt_automl/optimization.py#L241-L247)
- **현상 (실행 검증 확인)**:
  1. 문자열 이진 타깃을 사전순 정렬(`pd.Categorical`)하므로 `"불량"`/`"정상"`, `"Fail"`/`"Pass"`, `"NG"`/`"OK"`에서 **불량이 0번(음성), 정상이 1번(양성)**이 됩니다. 이 상태에서 역설계의 `minimize`(불량 최소화)를 돌리면 **정상 확률을 최소화(=불량률 최대화)**하는 위험한 레시피를 추천합니다.
  2. **다중 분류 역설계 파손**: 1단계는 `max(proba)`를, 2단계 Nelder-Mead는 무조건 `proba[:, 0]`을 최적화하고, 2단계 결과 업데이트에는 `multiclass` 분기가 빠져 조건과 예측값이 불일치하며, 몬테카를로(`L242-L246`)는 확률 행렬 전체를 `ravel()`해 평균하므로 항상 $100 / C\%$로 고정됩니다(실제 실행 시 `motor_fault_multi`에서 `minimize` 결과가 `0.5195 → 0.2771`로 가장 모호한 조건을 선택).
- **개선 방안**: `ExperimentConfig.positive_class`를 명시(기본값: 소수 클래스 또는 불량 키워드 우선)하고, 다중 분류 역설계에는 **목표 클래스(`target_class`) 선택 UI/인자**를 추가해 1·2·3단계가 모두 `probs[:, target_cls_idx]`를 일관 최적화하도록 수정하세요.

#### A-C4. 소표본(`n < 30`) 크래시 및 `registry.py` / `api_server.py` / `reporting.py` 보안 취약점
- **위치**: [engine_runner.py](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L31), [L216](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L216), [registry.py](file:///c:/python/open_minitab/omt_automl/registry.py#L226-L255), [api_server.py](file:///c:/python/open_minitab/omt_automl/api_server.py#L28-L73), [reporting.py](file:///c:/python/open_minitab/omt_automl/reporting.py#L241-L308)
- **현상**:
  1. **소표본 크래시**: `n <= 10`이면 `split_train_test`가 빈 Train을 생성하고, `n <= 24` 또는 fold 크기 `< 10`이면 `rng.choice(n, size=max(10, ...), replace=False)`에서 `ValueError` 크래시가 발생합니다.
  2. **Path Traversal (임의 폴더 삭제)**: `delete_experiment(exp_id)`가 `exp_id` 정규식·경로 경계 검증 없이 `shutil.rmtree(os.path.join(EXPERIMENTS_DIR, exp_id))`를 실행합니다.
  3. **`pickle.load` RCE 및 API 무인증/내부 경로 노출**: `load_experiment_artifact`가 서명 검증 없이 `pickle.load`를 호출하며, `/api/automl/*`는 인증 없이 서버 절대 경로(`artifact_path`, `dataset_path` 등)를 그대로 반환합니다.
  4. **HTML 보고서 Stored XSS & 마크다운 원문 노출**: [reporting.py](file:///c:/python/open_minitab/omt_automl/reporting.py#L241-L308)가 컬럼명·실험명·AI 해설을 `html.escape()` 없이 삽입하고 `full_markdown`을 HTML 변환 없이 그대로 출력합니다.
  5. **사내 LLM SSRF 위험**: [llm_assist.py](file:///c:/python/open_minitab/omt_automl/llm_assist.py#L512-L537)가 사용자 입력 URL로 `verify_ssl=False` POST 요청을 제한 없이 전송합니다.

---

### 🟠 높음 (High) — AutoML UI·성능·알고리즘·운영

| ID | 위치 | 현상 (실증 포함) | 개선 방안 |
| :--- | :--- | :--- | :--- |
| **A-H1** | [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L1140-L1147) | **대용량 JSON 브라우저 왕복 병목**: `automl-raw-df-store`·`automl-clean-df-store`·`automl-test-pred-store`에 전체 DataFrame을 JSON 문자열로 저장. 10만 행 데이터 시 30~50MB가 매 콜백마다 브라우저↔서버 왕복. | 서버 측 임시 세션 캐시(`Parquet`)에 저장하고 `dcc.Store`에는 `session_id` + 요약 메타만 유지. |
| **A-H2** | [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L2189-L2210) | **7단계 불필요 재학습 지연**: `render_step7_evaluation`이 `app-theme-store`를 구독하고 단계 숨김 여부와 무관하게 실행되어, **다크/라이트 전환 시마다 `compute_learning_curve`(다회 모델 재학습)를 재실행**하고 5단계 학습 완료 직후에도 백그라운드에서 즉시 지연 유발. | 평가·학습곡선 계산 결과를 `summary.json`/캐시에 저장하고, 테마 변경 콜백은 그래프 스타일만 갱신(또는 7단계 진입 시 lazy 계산). |
| **A-H3** | [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L2375-L2377) | **8단계 새 데이터 채점 치명 버그 (실증 완료)**: 결측이 섞여 CSV 타깃이 float(`0.0`/`1.0`)로 읽히면 `lmap.get('1.0', 0)`이 모든 양성(`1.0`)을 `0`으로 매핑해 F1/AUC/정확도가 완전히 붕괴. | 타깃 정규화 헬퍼(정수형 float `1.0 → "1"` 변환, 미지 라벨 경고·제외) 적용. |
| **A-H4** | [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L1628), [22_AutoML_Predict_Optimize.py](file:///c:/python/open_minitab/pages/22_AutoML_Predict_Optimize.py#L426), [reporting.py](file:///c:/python/open_minitab/omt_automl/reporting.py#L63) | **공정능력 PPM 항상 `0` 출력 버그**: `omt_stats.compute_capability`는 `ppm_expected`를 반환하나 AutoML UI·역설계·보고서 모두 존재하지 않는 키 `ppm_total`을 읽어 항상 `0 PPM` 출력. | `ppm_expected`로 키 통일(또는 `compute_capability`에 `ppm_total` 별칭 제공). |
| **A-H5** | [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L1862-L1942), [L2024-L2036](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L2024-L2036), [L2059-L2062](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L2059-L2062) | **학습/튜닝 예외 처리·진행률 부재 & 상태 불일치**: (1) 5단계 학습에 `try/except`와 비동기 진행률이 없어 오류 시 500 멈춤·서버 블로킹. (2) 6단계 모델 변경(`confirm`) 시 `feature_importance`는 갱신되지 않음. (3) 6단계 튜닝에서 성능이 악화(`0.895→0.890`)되어도 무조건 기존 모델을 덮어씀. | `try/except` + 백그라운드 Job(`dcc.Interval` 진행률), 튜닝은 CV 개선 시에만 반영(또는 선택 적용), 모델 확정 시 중요도 갱신. |
| **A-H6** | [stat_diagnosis.py](file:///c:/python/open_minitab/omt_automl/stat_diagnosis.py#L53-L55), [L199-L251](file:///c:/python/open_minitab/omt_automl/stat_diagnosis.py#L199-L251) | **사전진단 통계 오류 및 오탐**: (1) `pd.factorize`의 결측 `-1`이 제거되지 않고 유효 클래스로 오염. (2) 다중분류에서 임의 정수코드에 Pearson/ANOVA 적용(카이제곱 미구현). (3) ID 정규식이 `acid`, `fluid`, `grid` 등 정상 공정 컬럼을 오탐 제외. | `-1 → NaN` 치환, (수치/범주 × 수치/범주)별 정규 검정 매트릭스 적용, ID 정규식 경계 강화, Leakage는 자동 삭제 대신 사용자 확인. |
| **A-H7** | [engine_runner.py](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L111), [L257](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L257), [L848-L880](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L848-L880), [L1175](file:///c:/python/open_minitab/omt_automl/engine_runner.py#L1175) | **전처리/KNN OOM/순열중요도/튜닝 버그**: (1) `.astype(str).fillna("_MISSING_")` 순서 오류로 `"nan"` 문자열 학습. (2) KNN `(N, 600, P)` 3D 브로드캐스팅으로 5만 행 시 24GB OOM. (3) 순열 중요도 4회 반복 + `imp_sd==0` 시 임의 `t=5.0` 부여 + FDR 누락. (4) 튜닝 시 음수 타깃 `log1p` 역변환 폭발 위험. | `.fillna().astype(str)` 교정, `scipy.spatial.distance.cdist` 교체, 순열 10~20회 + 비모수/FDR, `log1p` 상태 동기화. |
| **A-H8** | [registry.py](file:///c:/python/open_minitab/omt_automl/registry.py#L34-L160), [L258-L316](file:///c:/python/open_minitab/omt_automl/registry.py#L258-L316) | **디스크 폭증·동시성·비동일 실험 비교**: (1) 매 실험마다 원본 CSV를 비압축 복제(이미 20회 실험에 50.9MB, 10.9MB CSV 중복 저장). (2) 매 읽기마다 `CREATE TABLE`/`WAL` 실행 및 비원자적 파일 덮어쓰기. (3) `compare_two_experiments`가 서로 다른 데이터셋·분할 실험에 강제 Paired 검정 수행 및 다중분류 클래스 인덱스 차 계산. | SHA-256 해시 기반 공용 `Parquet` 저장, `busy_timeout` + `os.replace()` 원자적 쓰기, 동일 타깃·분할 확인 후 0/1 오분류·McNemar 적용. |
| **A-H9** | [plots.py](file:///c:/python/open_minitab/omt_automl/plots.py#L574), [L704](file:///c:/python/open_minitab/omt_automl/plots.py#L704), [L1498-L1506](file:///c:/python/open_minitab/omt_automl/plots.py#L1498-L1506) | **차트 정확도 버그**: (1) HTML 보고서 ROC 곡선(`L574`) 끝점 순서가 `[0.0] + fpr_list + [1.0]`로 뒤집혀 대각선 지그재그 발생. (2) PDP가 `df.iloc[:120]`만 사용해 정렬 데이터에서 심각한 표본 편향. (3) 다중분류 PDP가 클래스 1 확률로 고정되며 라벨 미표기. | ROC 끝점을 `[1.0] + fpr_list + [0.0]`로 교정, PDP `df.sample(n=120, random_state=42)` 및 다중분류 대상 클래스 선택 지원. |
| **A-H10** | [policy.json](file:///c:/python/open_minitab/config/policy.json), [advisor/engine.py](file:///c:/python/open_minitab/omt_automl/advisor/engine.py#L277), [L441](file:///c:/python/open_minitab/omt_automl/advisor/engine.py#L441) | **정책 미강제 & Advisor 오판**: `policy.json`의 동시 Job 제한·허용 모델·메모리 제한이 런타임 미적용. 음의 왜도(`skew < -1.2`)에도 `log1p` 추천, Test 점수가 CV보다 높아도 "과적합 주의" 오경보. | 엔진 진입부에서 정책 검증·Semaphore 동시성 제어 강제, `skew > 1.2` 및 `val - test > 0` 방향성 반영. |
| **A-H11** | [offline/verify_system.py](file:///c:/python/open_minitab/offline/verify_system.py#L143), [21_AutoML_Experiments.py](file:///c:/python/open_minitab/pages/21_AutoML_Experiments.py#L103), [22_AutoML_Predict_Optimize.py](file:///c:/python/open_minitab/pages/22_AutoML_Predict_Optimize.py#L291) | **통합 검증 깨짐 & 부가 UI 결함**: (1) `verify_system.py`가 삭제된 `/doe` 경로를 체크해 현재 실행 시 실패. (2) 실험 이력 삭제 버튼이 확인 모달 없이 즉시 삭제 + `score_test=None` 시 포맷팅 크래시. (3) What-If UI가 12개 피처 초과는 잘라버리고, LSL/USL 미지정 시 `95/100/105` 하드코딩. | `verify_system.py`를 `/doe-design`, `/doe-analysis`로 갱신 및 다중분류 케이스 추가, 삭제 확인 모달 추가, 타깃 실제 스케일 기반 기본값 산출. |

### 🟡 보통 (Medium) & 🟢 낮음 (Low) — AutoML
- **모놀리스 구조 및 파일 인코딩**: [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py)가 2,649줄(134KB) 단일 파일이며, `20_AutoML_Workflow.py`와 `22_AutoML_Predict_Optimize.py` 선두에 UTF-8 BOM(`U+FEFF`)이 혼입되어 표준 `ast.parse()`(utf-8)가 실패합니다. 단계별 모듈 분할과 UTF-8(BOM 없음) 통일을 권장합니다.
- **UI 문구 정합성**: [20_AutoML_Workflow.py](file:///c:/python/open_minitab/pages/20_AutoML_Workflow.py#L944)의 `"🚀 Antigravity (구독 계정 · API 키 불필요)"` 라벨이 실제 동작(`GEMINI_API_KEY` 할당량 사용)과 불일치하며, [llm_assist.py](file:///c:/python/open_minitab/omt_automl/llm_assist.py#L503)에 이전 버튼명(`'내 키로 모델 조회'`)이 남아 있습니다.
- **기타**: `schemas.py` `__post_init__` 검증 및 기본 `split_method` 모순(`regression` + `stratified`), `device_manager.py` API `/health` 호출마다 CUDA 텐서 실행, `engine_runner.py:L22` 전역 `warnings.filterwarnings("ignore")`, `run_automl_experiment` vs `run_and_register_experiment`의 반환 튜플 순서 불일치.

---

## 3. 파트 2 — 전체 통계 · 품질(SPC/MSA/Cpk) · DOE · 공통 UI 감사

### 🔴 치명적 (Critical)

1. **필수 패키지 누락으로 클린/폐쇄망 환경 기동 불가** ([requirements.txt](file:///c:/python/open_minitab/requirements.txt))
   - 11개 통계·DOE 페이지 최상단에서 `from html2image import Html2Image`를 무조건 import하나 `requirements.txt`에 누락되어 있습니다. `app.py`가 `use_pages=True`로 전체 페이지를 import하므로 클린 `.venv`에서 앱 자체가 기동 실패합니다. (권장: `html2image` lazy import 또는 독립 HTML 보고서로 통일)
2. **2-Sample KS 단측 검정 대립가설 방향 100% 반전** ([4_Two_samples_ks-test.py](file:///c:/python/open_minitab/pages/4_Two_samples_ks-test.py#L103-L109), [L276](file:///c:/python/open_minitab/pages/4_Two_samples_ks-test.py#L276))
   - UI의 `H₀: 분포1 ≤ 분포2 (H₁: 분포1 > 분포2)`를 그대로 SciPy `alternative='greater'`에 전달합니다. SciPy의 `greater`는 CDF $F_1(x) > F_2(x)$, 즉 **분포 1이 더 작음($X_1 <_{st} X_2$)**을 검정하므로 정반대 결론이 나옵니다(실측 검증 완료: `greater`/`less` 반전 매핑 필요).
3. **2·3차 다항 회귀 비정규화 `pinv(X^T X)` 수치 폭발 — 기본 예제에서 계수 부호 역전** ([9_Correlation_Regression.py](file:///c:/python/open_minitab/pages/9_Correlation_Regression.py#L208-L210))
   - 내장 기본 데이터(`x = 150~220`)로 3차 회귀 실행 시 $\kappa(X^T X) = 3.14 \times 10^{19}$로 정밀도가 붕괴해 절편·2차·3차 계수 부호가 모두 뒤집히고 2차 회귀보다 SSE가 악화됩니다. $x$ 표준화 + QR/SVD(`lstsq`)로 교체해야 합니다.
4. **사내망 공유(`OMT_HOST=0.0.0.0`) 시 `debug=True` Werkzeug 디버거 노출 (RCE 위험)** ([app.py](file:///c:/python/open_minitab/app.py#L197-L215))
   - `fastapi` 미설치 기본 환경에서 `app.run(debug=True, host="0.0.0.0")`로 기동되어 네트워크상 누구나 원격 코드 실행 가능 상태가 됩니다. `0.0.0.0` 바인딩 시 `debug=False`를 강제해야 합니다.
5. **15개 통계·DOE 페이지 `component_to_html`의 HTML 이스케이프 누락 (XSS 및 리포트 파손)** ([10_DOE_Analysis.py](file:///c:/python/open_minitab/pages/10_DOE_Analysis.py#L34-L58) 외 14개 페이지)
   - `<100°C`나 `<script>`가 포함된 변수명/데이터가 이스케이프 없이 HTML 리포트 및 `Html2Image` 헤드리스 브라우저에 그대로 삽입됩니다.

### 🟠 높음 (High) — 통계·품질·DOE·UI 주요 결함

- **DOE 분석 ANOVA 비직교 블록 Adj SS -73% 오차** ([10_DOE_Analysis.py](file:///c:/python/open_minitab/pages/10_DOE_Analysis.py#L496-L535)): 개별 1-df Type III SS 합산으로 비직교 곡선항($X^2$) 블록 SS를 대폭 과소추정 → 축소 모형 Partial F-검정(`SSE_reduced - SSE_full`)으로 교정 필요.
- **DOE Y-기반 탐욕적 항 선택(1종 오류 팽창) & 교락 오표기·반정규도 부재** ([10_DOE_Analysis.py](file:///c:/python/open_minitab/pages/10_DOE_Analysis.py#L427-L485)): `df_err=1`까지 Y와 상관이 큰 항을 강제 투입해 p-value를 왜곡하고, 완전 교락 항을 "오차항 통합"으로 오표기. Lenth's PSE/반정규도 추가 권장.
- **One-way ANOVA Tukey 그룹 문자 `"BB"` 중복 버그 & Welch 시 사후검정 불일치** ([5_One_way_ANOVA.py](file:///c:/python/open_minitab/pages/5_One_way_ANOVA.py#L69-L101), [L310-L336](file:///c:/python/open_minitab/pages/5_One_way_ANOVA.py#L310-L336)): 기본 예제에서도 `설비 C`가 `"BB"`로 출력되며, Welch ANOVA 선택 시에도 등분산 Tukey HSD·합동 SD CI를 적용.
- **`omt_stats/core.py` 핵심 함수 3종 오류** ([core.py](file:///c:/python/open_minitab/omt_stats/core.py#L136-L145), [L280-L296](file:///c:/python/open_minitab/omt_stats/core.py#L280-L296), [L383](file:///c:/python/open_minitab/omt_stats/core.py#L383), [L424-L433](file:///c:/python/open_minitab/omt_stats/core.py#L424-L433)):
  - `compute_vif`: 완전 다중공선성(`x2=2*x1`)에서 `pinv` 축소로 **VIF = 1.0** 오반환.
  - `test_tost_equivalence`: 비대응에서 Welch SE + 등분산 자유도 혼용, 대응(`paired=True`)에서 각 배열 `NaN` 독립 제거로 쌍 밀림.
  - `check_spc_drift`: `n > 500` 시 비인접 추출로 단기 σ 과대추정.
  - `test_mcnemar`: `b == c`일 때 연속성 보정 통계량이 0이 아닌 양수 반환.
- **t-검정 3종 단측 검정력 부호 누락** ([1_One_sample_t-test.py](file:///c:/python/open_minitab/pages/1_One_sample_t-test.py#L292-L304), [2_Two_samples_t-test.py](file:///c:/python/open_minitab/pages/2_Two_samples_t-test.py#L382-L394), [3_Paired_samples_t-test.py](file:///c:/python/open_minitab/pages/3_Paired_samples_t-test.py#L303-L315)): 관측 효과가 대립가설과 반대 방향이어도 높은 검정력 출력.
- **2-Sample t-검정 실무형 보고서($n=2$) 크래시 & CI 기준선(`x=0`) 오표시** ([2_Two_samples_t-test.py](file:///c:/python/open_minitab/pages/2_Two_samples_t-test.py#L433), [L666](file:///c:/python/open_minitab/pages/2_Two_samples_t-test.py#L666)): `shapiro_p=None` 비교 크래시, 기준선이 `x=0`이 아닌 `x=mean_diff`에 표시됨.
- **분산 비교 검정 단측 결론 오판** ([12_Variance_Test.py](file:///c:/python/open_minitab/pages/12_Variance_Test.py#L320)): 단측 F-검정 `p=1.0`이어도 양측 Levene 검정과 OR 결합해 "유의한 차이 있음"으로 반대 결론.
- **MSA Gage R&R 4건 결함** ([8_MSA_Gage_RnR.py](file:///c:/python/open_minitab/pages/8_MSA_Gage_RnR.py#L45-L51), [L134-L138](file:///c:/python/open_minitab/pages/8_MSA_Gage_RnR.py#L134-L138), [L269-L302](file:///c:/python/open_minitab/pages/8_MSA_Gage_RnR.py#L269-L302), [L404-L456](file:///c:/python/open_minitab/pages/8_MSA_Gage_RnR.py#L404-L456)): 풀링 시 표 내부 `MS/MS_err ≠ F` 불일치, `n_rep >= 7` 시 `n_rep=2` 상수 폴백, `ms_rep == 0` 오판, Minitab 기본 α(0.25)를 0.05로 오기.
- **SPC 상수 데이터 전 구간 3σ 이탈 오탐** ([11_SPC_Control_Chart.py](file:///c:/python/open_minitab/pages/11_SPC_Control_Chart.py#L84-L105)): `[50.1]*30` 입력 시 부동소수점 오차로 30점 전체 Rule 1·2 오탐.
- **다크 모드 가독성 결함**:
  - [10_1_DOE_Design.py](file:///c:/python/open_minitab/pages/10_1_DOE_Design.py#L57-L61)의 라디오 `<label>`이 다크 모드에서 **흰 배경 위 흰 글자**로 보이지 않음.
  - 통계·품질·DOE **16개 페이지 전체**가 `app-theme-store` 미연동으로 Plotly 차트가 다크 모드에서도 하얀 박스로 고정됨.
- **`Html2Image` CWD 오염 및 멀티유저 Race Condition** (11개 페이지): `TemporaryDirectory`를 열어 놓고 `output_path`를 전달하지 않아 프로젝트 루트에 고정 파일명으로 생성·삭제 → 동시 접속 시 타 사용자 리포트 충돌.
- **입력 경계 미검증 크래시**: 동등성 검정(`1_4`, `2_2`) `sd=0` 0나눗셈, 공정능력(`7`) 소수 부분군 크기 `TypeError` 및 `bin_min >= bin_max` 크래시.

### 🟡 보통 (Medium) — 연계·폐쇄망·입력 일관성
- **도구 선택기 누락 및 핸드오프 단위 오염**: [0_Tool_Selector.py](file:///c:/python/open_minitab/pages/0_Tool_Selector.py)에 `/automl/experiments`가 누락되어 있으며, AutoML → DOE ① 핸드오프 시 이전 기본 단위(`℃`, `MPa`, `%`)가 초기화되지 않고 AutoML 변수명 뒤에 붙습니다. 또한 DOE ①(최대 8인자) vs DOE ②(최대 5인자) 상한이 불일치합니다.
- **폐쇄망(오프라인) 호환성**: `1_3`, `11`, `12`, `13` HTML 리포트가 `include_plotlyjs='cdn'`과 외부 Bootstrap CDN을 사용해 폐쇄망에서 빈 화면이 뜨며, [app.py](file:///c:/python/open_minitab/app.py#L11)가 `/assets/01_config.js`를 중복 로드하고 외부 MathJax CDN을 사용합니다.
- **공정능력·비율검정·DOE 세부**: 공정능력 단측 규격/정규성 검정 미지원 및 `core.py` `lsl >= usl` 방어 누락, 비율검정 단측 문구/CI 불일치, DOE 블록화 2FI 교락 무경고, DOE 확인실험 CI를 PI로 안내, 클립보드/CSV 파싱 방식의 페이지별 파편화, 통계·리포트 보일러플레이트 중복(15개 페이지).

---

## 4. 우선순위별 개선 로드맵

```mermaid
flowchart LR
    P1["Phase 1 (즉시)<br/>치명 버그 · 보안 패치"] --> P2["Phase 2 (핵심)<br/>AutoML 실엔진 교체 · 누수 제거"]
    P2 --> P3["Phase 3 (품질)<br/>통계·DOE 수치 교정 · 다크모드 통일"]
    P3 --> P4["Phase 4 (확장)<br/>대용량 성능 · 멀티유저 아키텍처"]
```

### Phase 1 — 즉시 수정 (보안 · 명백한 오답/크래시 패치)
1. **보안**: `app.py` `0.0.0.0` 시 `debug=False` 강제, `registry.py` `delete_experiment` Path Traversal 차단, `api_server.py` 내부 경로 비노출·인증·예외처리, `reporting.py` 및 15개 페이지 `component_to_html` `html.escape()` 적용.
2. **통계 즉시 오답 수정**: `4_Two_samples_ks-test.py` 단측 반전 교정, `9_Correlation_Regression.py` 표준화+QR/SVD 회귀 전환, `5_One_way_ANOVA.py` Tukey `"BB"` 중복 제거, `12_Variance_Test.py` 단측 OR 판정 교정, `omt_stats/core.py` `VIF`/`TOST`/`McNemar` 수정.
3. **AutoML 즉시 버그 수정**: `ppm_total`→`ppm_expected`, 8단계 `lmap` float 타깃 채점 교정, 3→5단계 점프 시 `auto_drop` 강제 적용, HTML 보고서 ROC 끝점 순서 교정, `offline/verify_system.py` `/doe-design`·`/doe-analysis` 갱신, `20`/`22` BOM 제거, `10_1_DOE_Design.py` 다크모드 라디오 배경 수정, `requirements.txt` 정리.

### Phase 2 — AutoML 실엔진 교체 및 ML 방법론 정합성 확보 (가장 중요)
1. **진짜 ML 백엔드 구축**: `.venv`에 상업용 오픈소스(`scikit-learn`, `lightgbm`, `xgboost`, `catboost` 또는 `autogluon.tabular`) 설치 및 `engine_runner.py`에 실제 알고리즘 백엔드 연결 (더 이상 `FastTreeStumpEnsemble`에 LightGBM/XGBoost 이름을 붙이지 않도록 분리).
2. **Data Leakage 완전 제거**: Fold 내부 전처리 `Pipeline`화, `GroupKFold`/`TimeSeriesSplit`/`StratifiedKFold` 연동, 분류 Log-Loss 기반 확률 추정.
3. **분류/역설계 도메인 정합성**: 이진 `positive_class` 명시, 다중 분류 역설계 `target_class` 지정 및 몬테카를로 수정, 6단계 튜닝 CV 기준 개선 판정·악화 시 덮어쓰기 방지, 순열 중요도 10~20회 반복+FDR 적용.

### Phase 3 — 통계·DOE 정밀도 고도화 및 UI/다크모드 통일
1. **DOE/MSA/SPC/공정능력 정교화**: DOE 비직교 블록 Partial F-검정 + 반정규도(Lenth's PSE) + 8인자 분석 지원, Gage R&R 풀링 ANOVA 표 분리 및 `D` 상수표 확장·α=0.25 교정, SPC 상수 톨러런스, 공정능력 단측 규격·정규성 검정.
2. **전 페이지 다크모드 & 폐쇄망 통일**: 공통 `apply_plotly_theme(fig, theme)`로 통계·DOE 16개 페이지 Plotly 차트 다크모드 대응, `Html2Image` CWD 충돌 제거 및 `include_plotlyjs=True` 독립 HTML 보고서 통일, `0_Tool_Selector.py` `/automl/experiments` 추가 및 DOE 핸드오프 단위 초기화.

### Phase 4 — 대용량·멀티유저 성능 및 유지보수 아키텍처 개선
1. **AutoML 메모리·디스크 최적화**: `dcc.Store`의 대용량 DataFrame JSON을 서버 측 임시 `Parquet` 세션 캐시로 이전, `registry.py` SHA-256 해시 중복제거 `Parquet` 저장소 + `os.replace()` 원자적 쓰기 + 상대경로 DB.
2. **비동기 학습 & 모듈화**: 5단계 AutoML 학습 백그라운드 실행(진행률 표시 + `policy.json` 동시 Job Semaphore), 7단계 학습곡선 캐싱(테마 전환 시 재계산 제거), 2,649줄 `20_AutoML_Workflow.py`의 단계별 모듈 분리 및 `omt_ui/` 공통 파서·리포트 추출.
