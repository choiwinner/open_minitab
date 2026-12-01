# Open Minitab × AutoGluon 통합 실행 계획서 (구현 AI 전달용)

> 대상 프로젝트: `c:\python\open_minitab` (Dash 2.14 멀티페이지 통계 앱)
> 목표: **통계(Minitab) 진단 → AutoML(AutoGluon) 학습·튜닝 → 통계적 검증·해석 → 최적화 → 보고서**를 하나의 워크플로우로 묶고, **단독 실행**과 **외부 AI 연동(REST / MCP / LLM)**을 모두 지원한다.

---

## 0. 설계 원칙

| # | 원칙 | 의미 |
|---|---|---|
| P1 | **엔진과 UI 분리** | AutoGluon은 Dash 프로세스에서 import 하지 않는다. 별도 uv 프로젝트(`automl/`)에서 서비스로 실행 |
| P2 | **하나의 API, 여러 클라이언트** | Dash UI, CLI, 외부 AI(MCP), 타 시스템 모두 같은 엔진 API를 호출 |
| P3 | **통계와 ML 연결** | ML 전에는 통계로 데이터를 진단하고, ML 뒤에는 통계로 결과를 검증 (가설검정, CI, TOST, Cpk) |
| P4 | **사람이 결정하는 구조** | 추천(Advisor)은 근거와 수치를 함께 보여 주고, 엔지니어가 항목별로 적용하거나 무시 |
| P5 | **폐쇄망 우선** | CDN·인터넷 다운로드에 의존하지 않음. wheelhouse·모델 가중치·JS 자산을 모두 로컬에 둠 |
| P6 | **AI는 선택 사항** | LLM이 없어도 규칙 기반 Advisor·요약만으로 완전히 동작. LLM은 성능을 높이는 계층 |
| P7 | **재현성** | 모든 실험은 config, 데이터 해시, 패키지 버전, seed를 저장하고, 같은 설정으로 다시 실행할 수 있음 |
| P8 | **상업 라이선스 준수** | 허용 목록 정책(`policy.yaml`)에 따라 비상업 라이선스 모델·프리셋을 엔진 단계에서 차단 |

---

## 1. 현재 프로젝트 진단 결과 (계획에 반영할 사항)

| 항목 | 현황 | 조치 |
|---|---|---|
| 구조 | `app.py` + `pages/*.py` 16개. `register_page` 사용, `NAV_GROUPS`로 사이드바 구성 | 새 그룹 `🤖 머신러닝 (AutoML)` 추가 |
| 공통 코드 | `component_to_html`, 리포트 HTML 생성, 버튼 스타일이 **모든 페이지에 중복** | 새 기능은 `common/`에 공통 모듈로 작성. 기존 페이지 이전은 선택 사항 |
| 통계 로직 | 계산 코드가 Dash 콜백 안에 섞여 있어 다른 곳에서 재사용할 수 없음 | 순수 함수 패키지 `omt_stats`로 분리 (엔진과 UI가 함께 사용) |
| 의존성 불일치 | `requirements.txt`는 pandas 2.1.4 / numpy 1.26.2인데, 실제 `.venv`는 **pandas 3.0.3 / numpy 2.4.6 / torch 2.12** 설치. `html2image`, `openpyxl`, `dash-uploader`는 명세에 없음 | Phase 0에서 정리. AutoGluon은 별도 환경에 두어 충돌 방지 |
| 폐쇄망 비호환 | `app.py`가 MathJax를 CDN에서 로드. 리포트가 Bootstrap CDN, `include_plotlyjs='cdn'` 사용 | 로컬 자산으로 교체. 리포트는 plotly.js 인라인 포함 |
| 이미지 리포트 | `html2image` 사용 (Chrome/Edge 필요) | 그대로 유지. 새 리포트는 HTML 단일 파일을 기본으로 함 |
| 도구 선택기 | `0_Tool_Selector.py`의 `TOOLS` 딕셔너리와 `NODES` 결정 트리 | AutoML 항목과 키워드, 트리 분기 추가 |
| Python | 3.12.4 | AutoGluon 지원 범위 안 (3.10~3.13, 설치 버전 기준 재확인) |

---

## 2. 목표 아키텍처

```mermaid
flowchart LR
    subgraph UI["Dash 앱 (.venv, 기존 환경)"]
        P1["기존 통계 페이지 16종"]
        P2["AutoML 페이지 3종"]
        C1["common/automl_client.py"]
    end
    subgraph ENG["AutoML 엔진 (automl/.venv, 독립 uv 프로젝트)"]
        API["FastAPI 서비스 :8765"]
        CORE["omt_automl 코어"]
        JOB["학습 Job 서브프로세스"]
        MCP["MCP 서버 (stdio)"]
        CLI["CLI"]
    end
    ST["omt_stats (순수 통계 패키지, 양쪽 설치)"]
    WS[("automl_workspace/ (데이터셋, 실험, registry.sqlite3)")]
    EXT["외부 AI / 사내 LLM"]

    P2 --> C1 -->|HTTP| API --> CORE
    CORE --> JOB
    CORE --> WS
    JOB --> WS
    CLI --> CORE
    MCP --> CORE
    EXT -->|MCP / REST| MCP
    CORE -->|선택: OpenAI 호환 API| EXT
    P1 --> ST
    CORE --> ST
```

### 2.1 별도 프로세스와 별도 venv를 쓰는 이유
1. **의존성 격리**: AutoGluon은 pandas/numpy/scikit-learn/torch 버전 범위가 정해져 있어 기존 `.venv`(pandas 3.x)와 충돌할 수 있다.
2. **안정성**: 학습 중 CPU·메모리를 크게 쓰므로, Dash 콜백이 멈추거나 OOM으로 웹앱이 함께 죽는 것을 막아야 한다.
3. **단독 실행과 외부 연동**: 엔진만 따로 띄워도 CLI·REST·MCP로 모든 기능을 쓸 수 있다.
4. **확장**: 나중에 엔진만 GPU 서버로 옮길 때 `OMT_AUTOML_URL`만 바꾸면 된다.

> 사용자 규칙("uv + `.venv`")에 맞춰 엔진은 `automl/` 하위의 독립 uv 프로젝트로 만들고, 가상환경 이름은 `automl/.venv`로 한다.

### 2.2 프로세스 모델
- **엔진 서비스**: `automl\.venv\Scripts\python.exe -m omt_automl serve --host 127.0.0.1 --port 8765`
  - Dash가 처음 호출할 때 `/health`가 실패하면 자동으로 띄운다 (`OMT_AUTOML_AUTOSTART=1`, 기본값).
  - 불러온 `TabularPredictor`는 LRU 캐시(기본 3개)에 보관해 What-if 예측 지연을 줄인다.
- **학습 Job**: 서비스가 `python -m omt_automl run-job --job-dir <dir>` 서브프로세스로 실행한다.
  - 동시 실행 수 기본 1 (`max_concurrent_jobs`), 나머지는 FIFO 큐에 넣는다.
  - 진행 상태는 `status.json`과 `train.log`로 공유한다.
  - 취소 시 `psutil`로 프로세스 트리를 종료하고 상태를 `cancelled`로 기록한다.
- **Dash**: `dcc.Interval`(2초)로 `/jobs/{id}`를 폴링한다. background callback은 쓰지 않는다.

---

## 3. 통합 분석 워크플로우 (7단계)

```mermaid
flowchart TD
    S1["① 데이터 준비: 업로드, 컬럼 역할 지정"] --> S2["② 통계 사전진단 (Minitab 기능)"]
    S2 --> S3["③ 튜닝 Advisor: 설정 추천과 검증"]
    S3 --> S4["④ AutoGluon 학습 (분류/회귀)"]
    S4 --> S5["⑤ 평가·해석·통계 검증"]
    S5 --> S6["⑥ 최적화 / What-if / 예측 Cpk"]
    S5 --> S7["⑦ 보고서 (HTML/MD/JSON/Excel)"]
    S6 --> S7
    S5 -->|"사후 Advisor: 다음 실험 제안"| S3
    S6 -->|"확인 실험 설계"| DOE["기존 DOE 페이지"]
    S2 -->|"상세 분석 이동"| OLD["기존 통계 페이지 (회귀, ANOVA, Cpk 등)"]
```

| 단계 | 통계(Minitab) 역할 | ML(AutoGluon) 역할 | 산출물 |
|---|---|---|---|
| ① 데이터 준비 | 기술통계, 결측·중복 집계 | 컬럼 타입 추론 (numeric/category/text/datetime) | `dataset.parquet`, `schema.json` |
| ② 사전진단 | 정규성(AD/Shapiro), Grubbs 이상점, I-MR 관리도 + Nelson 규칙(타깃 드리프트), 상관(Pearson/Spearman + FDR), ANOVA/Kruskal, χ²/Cramér's V, VIF, 공정능력(규격 입력 시) | 상호정보량(MI), 누수 의심 탐지 | `stat_diagnosis.json`, 진단 그래프 |
| ③ Advisor | 진단 결과를 근거로 사용 | preset, metric, 검증 방식, 탐색 공간, 시간 예산 추천과 Config Linter | `config.json` (적용 이력 포함) |
| ④ 학습 | – | `TabularPredictor.fit` (bagging, stacking, HPO) | 모델 디렉토리, 리더보드 |
| ⑤ 평가·해석 | 잔차 4분할도, 지표 Bootstrap 95% CI, McNemar, Paired t/Wilcoxon, **TOST**(단순 모델과 최고 모델의 동등성), 순열 중요도 p-value | leaderboard, feature_importance, OOF 예측, PDP/ICE | `evaluation.json`, 그래프 |
| ⑥ 최적화 | 예측 분포 기반 **예측 Cp/Cpk**, 확인 실험을 위한 DOE 연결 | 대리모형(surrogate) 역설계, What-if | 최적 조건 후보 표 |
| ⑦ 보고서 | 통계 표·해석 문장 | 모델 요약 | `report.html`, `summary.md`, `summary.json`, `tables.xlsx` |

---

## 4. 디렉토리 구조 (최종)

```text
open_minitab/
├── app.py                          # [수정] NAV_GROUPS에 AutoML 그룹 추가, MathJax 로컬화
├── requirements.txt                # [수정] 실제 사용 패키지와 버전 동기화
├── common/                         # [신규] Dash 전용 공통 모듈 (기존 .venv)
│   ├── __init__.py
│   ├── ui.py                       # 카드, 버튼, 경고, 표 등 스타일 컴포넌트 (theme.css 클래스 사용)
│   ├── report_html.py              # component_to_html 통합본, 오프라인 HTML 리포트 빌더
│   ├── automl_client.py            # 엔진 REST 클라이언트 + 서비스 자동 실행 (ensure_service)
│   └── handoff.py                  # 페이지 간 데이터 전달 (session Store 스키마)
├── packages/
│   └── omt_stats/                  # [신규] 순수 통계 함수 패키지 (Dash 의존 없음)
│       ├── pyproject.toml
│       ├── src/omt_stats/
│       │   ├── descriptive.py      # 기술통계, 결측, 왜도/첨도
│       │   ├── normality.py        # Shapiro, Anderson-Darling
│       │   ├── outlier.py          # 반복 Grubbs, IQR
│       │   ├── group_tests.py      # t-검정, Welch, ANOVA, Kruskal, Tukey, Levene
│       │   ├── paired.py           # Paired t, Wilcoxon, McNemar
│       │   ├── equivalence.py      # TOST (1/2-sample, paired)
│       │   ├── correlation.py      # Pearson/Spearman + BH-FDR, VIF
│       │   ├── categorical.py      # χ², Fisher, Cramér's V, 비율 CI
│       │   ├── capability.py       # Cp/Cpk/Pp/Ppk/PPM
│       │   ├── spc.py              # I-MR 관리 한계, Nelson Rules 1~4
│       │   └── bootstrap.py        # 지표 Bootstrap CI, 차이 CI
│       └── tests/
├── automl/                         # [신규] 독립 uv 프로젝트 (AutoML 엔진)
│   ├── pyproject.toml / uv.lock / .venv/
│   ├── policy.yaml                 # 허용 프리셋·모델 유형, 리소스 한도, LLM 정책
│   ├── README.md
│   ├── src/omt_automl/
│   │   ├── __main__.py             # serve | run-job | mcp | cli 하위 명령
│   │   ├── settings.py             # 환경변수와 경로 설정 (pydantic-settings)
│   │   ├── schemas.py              # ExperimentConfig, Recommendation, JobStatus 등 pydantic 모델
│   │   ├── data/
│   │   │   ├── store.py            # 데이터셋 저장, 해시, 스키마
│   │   │   └── profiler.py         # 컬럼 프로파일, 타입 추론, 역할 후보 (ID/시간/그룹)
│   │   ├── diagnosis/
│   │   │   └── stat_bridge.py      # omt_stats 호출로 사전진단 수행
│   │   ├── advisor/
│   │   │   ├── rules_pre.py        # 학습 전 규칙 (R01~R22)
│   │   │   ├── rules_post.py       # 학습 후 규칙 (Q01~Q12)
│   │   │   ├── linter.py           # 설정 모순·비용 검사
│   │   │   ├── cost_model.py       # 예상 학습 시간·메모리 추정
│   │   │   ├── search_spaces.py    # 모델별 추천 탐색 공간 템플릿 (데이터 규모별)
│   │   │   └── engine.py           # 규칙 실행과 config 병합 (accept/reject 이력)
│   │   ├── training/
│   │   │   ├── splitter.py         # random/stratified/group/time 테스트 분할
│   │   │   ├── config_builder.py   # ExperimentConfig를 AutoGluon 인자로 변환 (space 변환 포함)
│   │   │   ├── trainer.py          # fit 실행, 로그 파싱, 상태 기록
│   │   │   └── capabilities.py     # 설치 버전의 presets·모델 키 런타임 조회 + 정책 필터
│   │   ├── evaluation/
│   │   │   ├── metrics.py          # 지표 + Bootstrap CI
│   │   │   ├── compare.py          # 모델·실험 통계 비교 (McNemar, paired, TOST)
│   │   │   └── figures.py          # Plotly figure 생성 (JSON 직렬화)
│   │   ├── explain/
│   │   │   ├── importance.py       # 순열 중요도 (p-value 포함)
│   │   │   ├── pdp.py              # PDP/ICE, 2D 교호작용
│   │   │   └── shap_optional.py    # (선택) SHAP
│   │   ├── optimize/
│   │   │   ├── whatif.py
│   │   │   ├── inverse.py          # differential_evolution 역설계
│   │   │   └── capability_sim.py   # 예측 Cpk 시뮬레이션
│   │   ├── reporting/
│   │   │   ├── narrator.py         # 규칙 기반 한국어 요약 문장
│   │   │   ├── builder.py          # HTML/MD/JSON/Excel 생성
│   │   │   └── templates/*.html.j2
│   │   ├── registry.py             # 실험 메타데이터 (SQLite)
│   │   ├── jobs.py                 # 큐, 서브프로세스, 취소, 상태
│   │   ├── api/                    # FastAPI 라우터
│   │   ├── mcp_server.py           # MCP 도구 정의
│   │   └── llm/
│   │       ├── provider.py         # OpenAI 호환 클라이언트 (사내 vLLM/Ollama 등)
│   │       ├── privacy.py          # 데이터 최소화 (none/summary/sample)
│   │       └── assist.py           # LLM 보강 요약, 추천 설명, 다음 실험 제안
│   └── tests/
├── pages/
│   ├── 20_AutoML_Workflow.py       # [신규] /automl 마법사형 통합 워크플로우
│   ├── 21_AutoML_Experiments.py    # [신규] /automl/experiments 실험 관리·비교
│   └── 22_AutoML_Predict.py        # [신규] /automl/predict 예측·What-if·최적화
├── assets/
│   ├── automl.css                  # [신규] 라이트/다크 테마 변수 사용
│   └── vendor/mathjax/             # [신규] 오프라인 MathJax
├── sample_data/automl/
│   ├── make_samples.py             # 합성 데이터 생성기 (seed 고정)
│   ├── defect_classification.csv
│   └── thickness_regression.csv
├── offline/
│   ├── build_wheelhouse.ps1        # 인터넷 PC: wheel, 소스, 가중치 수집
│   ├── install_offline.ps1         # 폐쇄망 설치
│   └── verify_install.py           # 설치 검증 (3개 문제 유형을 소규모로 학습)
├── docs/automl/                    # API, MCP, 사용자 가이드
└── automl_workspace/               # [런타임, .gitignore]
    ├── datasets/<dataset_id>/{data.parquet, schema.json, profile.json, diagnosis.json}
    ├── experiments/<exp_id>/{config.json, status.json, train.log, model/, artifacts/, report/}
    └── registry.sqlite3
```

---

## 5. 핵심 데이터 계약 (스키마)

엔진, UI, 외부 AI가 공유하는 **버전 관리 계약**이다. 모든 JSON에 `schema_version`을 넣는다.

### 5.1 컬럼 역할 (`schema.json`)
`target | feature | ignore | id | group | time | weight`. 타입은 `numeric | categorical | text | datetime`이며 사용자가 재지정할 수 있다.

### 5.2 `ExperimentConfig` (요약 예시)
```json
{
  "schema_version": "1.0",
  "name": "불량예측_v3",
  "dataset_id": "ds_20261115_ab12",
  "target": "불량여부",
  "problem_type": "auto",
  "eval_metric": "average_precision",
  "split": {"method": "group", "test_size": 0.2, "group_col": "lot_id", "time_col": null, "seed": 42},
  "mode": "standard",
  "time_limit_sec": 1800,
  "presets": "high_quality",
  "bagging": {"num_bag_folds": 5, "num_bag_sets": 1, "num_stack_levels": 1, "dynamic_stacking": "auto"},
  "hpo": {"enabled": false, "num_trials": 20, "searcher": "auto", "scheduler": "local"},
  "hyperparameters": null,
  "search_space": {
    "GBM": [{"learning_rate": {"type": "real", "lower": 0.01, "upper": 0.1, "log": true},
             "num_leaves": {"type": "int", "lower": 16, "upper": 128}}]
  },
  "excluded_model_types": ["KNN"],
  "sample_weight": "balance_weight",
  "calibrate_decision_threshold": true,
  "quantile_levels": null,
  "target_transform": null,
  "resources": {"num_cpus": "auto", "num_gpus": 0, "max_memory_ratio": 0.8},
  "deployment": {"refit_full": false, "infer_limit_ms_per_row": null, "keep_only_best": false},
  "spec_limits": {"lsl": null, "usl": null, "target": null},
  "advisor_trace": [{"rule_id": "R03", "action": "accepted", "changes": {"eval_metric": ["accuracy", "average_precision"]}}]
}
```
- `config_builder.py`가 이 스키마를 AutoGluon 인자(`TabularPredictor(...)`, `fit(...)`)로 변환한다. `search_space`는 `autogluon.common.space.Real/Int/Categorical`로 바꾼다.
- `mode`: `quick`(목표와 시간만 입력) / `standard` / `expert`(모델별 하이퍼파라미터·탐색 공간·`ag_args_*`를 직접 편집).
- `target_transform`(`log1p` 등)은 엔진이 AutoGluon 바깥에서 변환·역변환하는 래퍼로 처리한다.

### 5.3 `status.json`
```json
{"exp_id": "...", "state": "queued|running|succeeded|failed|cancelled",
 "stage": "split|fit|evaluate|explain|report", "progress": 0.42,
 "elapsed_sec": 512, "time_limit_sec": 1800,
 "live_models": [{"model": "LightGBM_BAG_L1", "score_val": 0.871, "fit_time": 12.3}],
 "message": "LightGBM 학습 중", "error": null}
```
`live_models`는 `train.log`에서 `Fitting model:` 줄과 `= Validation score` 줄을 파싱해 채운다.

### 5.4 `summary.json` (보고서와 외부 AI용 핵심 계약)
`dataset`(행·열 수, 해시), `diagnosis_highlights`, `config`, `environment`(python, autogluon, OS, CPU/GPU), `leaderboard_top`, `best_model`, `test_metrics`(값, 95% CI), `feature_importance_top`(importance, p_value), `statistical_tests`, `post_advice`, `warnings`, `narrative_ko`를 담는다. **원본 데이터 행은 포함하지 않는다.**

---

## 6. 하이퍼파라미터 튜닝 전략과 튜닝 Advisor

### 6.1 튜닝 계층 (AutoGluon 권장 순서 반영)
1. **Preset과 시간 예산**: 가장 효과가 큼. 설치 버전의 preset 목록은 `capabilities.py`가 런타임에 조회하고 `policy.yaml`로 거른다.
2. **Bagging / Stacking**: `num_bag_folds`, `num_bag_sets`, `num_stack_levels`, `dynamic_stacking`
3. **평가지표, 가중치, 임계값**: `eval_metric`, `sample_weight`, `calibrate_decision_threshold`
4. **모델 선택**: `excluded_model_types`, 모델별 고정 하이퍼파라미터
5. **HPO**: `hyperparameter_tune_kwargs` + 탐색 공간. 비용이 크므로 Linter가 예상 시간을 경고한다.
6. **배포 최적화**: `refit_full`, `infer_limit`, `keep_only_best`, `save_space`

### 6.2 학습 전 Advisor 규칙 (`rules_pre.py`)
각 규칙은 `Recommendation{id, category, severity(info/warn/critical), title, evidence(수치 근거), param_changes{key: [현재, 추천]}, confidence, doc_ref}`를 반환한다.

| ID | 조건 (진단 결과) | 추천 | 근거 표시 예 |
|---|---|---|---|
| R01 | 행 < 1,000 | `best_quality`, bag 5~10, `num_bag_sets` 2~3, stack 0~1 | "행 742개: 반복 k-fold로 분산 감소" |
| R02 | 행 > 1,000,000 | `medium/good`, HPO 끔, 느린 모델 제외, 학습 표본 추출 검토 | 예상 학습 시간 |
| R03 | 이진 분류, 소수 클래스 < 10% | metric `average_precision` 또는 `f1`/`balanced_accuracy`, `sample_weight=balance_weight`, 임계값 보정, 층화 분할 | 클래스 비율과 비율 CI |
| R04 | 다중 분류, 표본 < 10개인 클래스 | 병합 또는 제외 확인 요청 | 클래스별 개수 |
| R05 | 회귀, 타깃 양수이고 \|왜도\| > 1 | `target_transform=log1p` 검토, MAE 함께 보고 | 왜도, AD p-value |
| R06 | 회귀, Grubbs 이상점이 유의함 | 원인 확인 요청, `mean_absolute_error`, 분위 회귀 검토 | G, p-value |
| R07 | 시간 컬럼 있음 + I-MR 이탈(Nelson) | `split.method=time`, 랜덤 분할 시 누수 경고 | 위반 규칙과 시점 |
| R08 | lot/wafer 같은 그룹 컬럼 있음 | `split.method=group`, AutoGluon `groups`로 fold 분할 | 그룹 수, 그룹당 행 수 |
| R09 | 누수 의심 (\|r\| ≥ 0.95, MI 극단값, 범주 하나로 완전 분리) | 제외 (**critical**, 확인 필수) | 상관계수, 분리율 |
| R10 | ID 형태 (고유값 비율 > 0.95, 연속 정수) | `ignore` | 고유값 비율 |
| R11 | 결측 > 50% 컬럼 | 제외하거나 결측 지시 변수 유지 | 결측률 |
| R12 | 상수 또는 준상수 컬럼 | 제외 | 최빈값 비율 |
| R13 | 다중공선성 (VIF > 10 또는 \|r\| > 0.9 쌍) | 예측 성능에는 영향이 적다고 안내하고, 해석 시 주의 문구 추가 | VIF 표 |
| R14 | 특성 수 > 행 수 | `feature_prune_kwargs`, 규제 강화 탐색 공간 | p/n 비율 |
| R15 | 텍스트 컬럼 | n-gram 기본 처리 안내, 필요 시 제외 | 평균 길이 |
| R16 | GPU 사용 가능 | `num_gpus=1` (NN/CatBoost 등) | 감지된 장치 |
| R17 | 목표 "배포 속도" | `infer_limit`, `refit_full`, 배포용 preset | 목표 지연 |
| R18 | 목표 "해석성" | 해석 가능한 preset 또는 LR/GBM 위주 구성 | – |
| R19 | 목표 "예측 구간 필요" (회귀) | `problem_type=quantile`, `[0.05, 0.5, 0.95]` | – |
| R20 | 사용자가 HPO 요청 | 데이터 규모에 맞춘 `search_spaces.py` 템플릿, `num_trials` 제안, bagging과 함께 쓸 때 비용 경고 | 예상 시간 |
| R21 | 시간 예산과 preset 불일치 | preset 또는 시간 조정 | `cost_model` 추정값 |
| R22 | 규격(LSL/USL) 입력 | 회귀 후 예측 Cpk 분석 활성화 | 현재 Cpk |

### 6.3 Config Linter (`linter.py`)
수동 설정의 모순과 위험을 검사하고, **실행 전에 반드시 통과**해야 한다 (warn은 확인 후 진행 가능).
- `num_stack_levels > 0`인데 `num_bag_folds < 2` → error
- `problem_type`과 `eval_metric` 불일치 (예: 회귀 + `roc_auc`) → error
- 정책상 금지된 preset이나 모델 → error
- `time_limit`이 preset 최소 권장 시간보다 짧음 → warn
- HPO trials × bag folds × 모델 수로 계산한 예상 시간이 `time_limit`의 3배 초과 → warn
- 그룹 컬럼이 있는데 랜덤 분할 → warn
- 예상 메모리가 가용 RAM × `max_memory_ratio` 초과 → warn

### 6.4 학습 후 Advisor (`rules_post.py`) → "다음 실험 제안"
| ID | 관찰 | 제안 |
|---|---|---|
| Q01 | 검증 점수와 테스트 점수 차이가 크고 CI가 겹치지 않음 | 과적합 의심 → bag/sets 증가, stack 축소, 그룹·시간 분할 재확인 |
| Q02 | 시간 부족으로 건너뛴 모델이 많음 (로그) | `time_limit` 증가 또는 느린 모델 제외 |
| Q03 | L2 앙상블 이득 < 0.5% | `num_stack_levels=0`으로 단순화 |
| Q04 | 단일 모델이 최고 앙상블과 **TOST로 동등** | 단순 모델로 배포 권장 (추론 속도, 해석성) |
| Q05 | 순열 중요도 p > 0.05이거나 중요도 ≤ 0인 특성 | 제거 후 재실험 (A/B 비교 자동 설정) |
| Q06 | 분류 혼동이 특정 클래스 쌍에 집중 | 임계값 보정, 클래스 병합, 가중치 조정 |
| Q07 | 회귀 잔차가 비정규이거나 이분산 | 타깃 변환, 분위 회귀 |
| Q08 | 회귀 잔차와 관측 순서 사이 패턴 (런 검정) | 시간 드리프트 → 시간 분할, 시간 파생 변수 |
| Q09 | 최고 모델 추론 시간이 목표 초과 | `refit_full`, `infer_limit`, 경량 모델 |
| Q10 | 학습 곡선 기울기가 큼 (선택 기능: 25/50/75/100% 표본 학습) | 데이터 추가 수집 권장 |
| Q11 | 실패한 모델 있음 | 원인 로그 요약, 제외 권장 |
| Q12 | 확률 보정 불량 (ECE 큼) | 보정 옵션 |

UI에서 제안을 항목별로 `[적용]`하면 **config diff**를 보여 준 뒤 "추천 설정으로 재실험"을 한 번에 실행할 수 있다. 부모 실험 ID를 기록해 실험 계보를 남긴다.

### 6.5 탐색 공간 템플릿 (`search_spaces.py`)
- GBM, CAT, XGB, RF, XT, NN_TORCH, FASTAI, LR, KNN과 설치 버전에서 지원하는 추가 모델 키에 대해 소형(< 5k), 중형, 대형 3단계 템플릿을 둔다.
- 소형 데이터는 규제를 강화한다 (`min_data_in_leaf`↑, `max_depth`↓, `l2`↑).
- 전문가 모드 UI에서 템플릿을 불러와 폼 또는 JSON으로 수정한다. 스키마 검증과 Linter를 거친다.

---

## 7. 평가·해석·시각화 명세 (모두 Plotly, figure JSON으로 저장)

| 구분 | 그래프/표 |
|---|---|
| 공통 | 리더보드 막대 (score_val, fit/pred time), **정확도와 추론시간 파레토 산점도**, 앙상블 구성 가중치 (조회 가능한 경우), 순열 중요도 막대 (오차막대, 유의 표시 p < α), PDP/ICE (상위 k), 2D PDP 히트맵 (상위 2개 교호작용) |
| 회귀 | 실측 vs 예측 (y=x, 규격선), **잔차 4분할도** (기존 회귀 페이지와 같은 형식), 잔차 vs 상위 특성, 오차 히스토그램, 분위 회귀 시 구간 커버리지, RMSE/MAE/R²/MAPE + Bootstrap 95% CI |
| 분류 | 혼동행렬 (건수/정규화), ROC + AUC CI, PR 곡선, 보정 곡선 (Reliability), 임계값별 Precision/Recall/F1, Lift/Gain, 클래스별 지표 표 |
| 통계 비교 | 모델 쌍 McNemar (분류), 절대오차 Paired t/Wilcoxon (회귀), 지표 차이 Bootstrap CI, **TOST 동등성** (마진 δ 입력), OOF 예측(`get_oof_pred_proba`) 기반 CV 비교 |
| 사전진단 | 결측 히트맵, 타깃 분포와 정규확률도, 타깃 I-MR 관리도, 상관 히트맵, 특성 스크리닝 표 (p, FDR q, 효과크기) |

- 라이트/다크 테마별 Plotly 템플릿 2종을 `common/ui.py`(UI)와 `reporting`(리포트, 라이트 고정)에 정의한다.
- PDP와 What-if는 학습 데이터 범위 밖 값을 **외삽 경고**로 표시한다.

---

## 8. 최적화·What-if·예측 Cpk

1. **What-if**: 기준 행(중앙값 또는 선택 행)에서 시작해 상위 k개 특성을 슬라이더·드롭다운으로 바꾸며 실시간으로 예측한다 (서비스 캐시 모델 사용, 목표 < 300 ms).
2. **역설계** (`inverse.py`): 목표(최대화 / 최소화 / 목표값)와 제약(조정 가능한 특성, 범위, 고정값)을 받아 `scipy.optimize.differential_evolution`으로 상위 N개 후보 조건을 찾는다. 결과에는 예측값, 불확실성(분위 모델 또는 bag 하위 모델 분산), 외삽 여부를 표시한다.
3. **예측 Cpk** (`capability_sim.py`): 최적 조건 주변 입력 변동(학습 데이터의 조정 인자 산포)을 몬테카를로로 표본 추출 → 예측 출력 분포 → `omt_stats.capability`로 Cp/Cpk/PPM을 계산하고 현재 Cpk와 비교한다.
4. **확인 실험 연결**: 최적 조건 ± 범위를 handoff Store에 담아 기존 `/doe` 페이지 요인 범위를 미리 채운다.

---

## 9. 보고서

- **형식**: ① 단일 HTML (plotly.js와 CSS 인라인, **외부 URL 0개**), ② `summary.md` (경영진 요약), ③ `summary.json` (§5.4), ④ `tables.xlsx` (openpyxl), ⑤ (선택) 차트별 PNG (kaleido, 폐쇄망 설치 가능 여부 Phase 0에서 확인)
- **템플릿**: Jinja2 (`reporting/templates`)
- **목차**:
  1. 요약 (목적, 데이터, 최고 모델, 핵심 성능과 CI, 상위 5개 인자, 권고 3줄)
  2. 데이터 개요와 품질
  3. 통계 사전진단 (경고와 조치 내역)
  4. 실험 설정 (Advisor 적용 이력 포함)과 재현성 정보
  5. 모델 리더보드
  6. 테스트셋 성능 평가
  7. 인자 영향도 해석 (중요도, PDP)
  8. 모델 비교 통계 검정
  9. 최적 조건과 예측 Cpk (실행한 경우)
  10. 한계와 주의사항 (외삽, 데이터 기간, 누수 검사, 인과 아님)
  11. 부록 (환경, 전체 하이퍼파라미터, 로그 요약)
- **요약 생성기** (`narrator.py`): 결정적 규칙 기반 한국어 문장 (예: R² 구간별 해석, AUC 등급, p-value 해석). LLM 보강을 켜면 별도 단락에 "AI 생성 문구" 표시를 붙이고, 수치는 반드시 `summary.json` 값만 인용하도록 프롬프트로 제한한다.
- Dash 화면에서 "📥 HTML 보고서 / 📄 요약 MD / 📊 Excel / 🧾 JSON" 다운로드 버튼을 제공한다.

---

## 10. 외부 AI 연동

### 10.1 REST API (FastAPI, 기본 `127.0.0.1` 바인딩)
| 메서드 | 경로 | 설명 |
|---|---|---|
| GET | `/health`, `/capabilities` | 상태, 설치 버전, 허용 preset·모델, GPU |
| POST/GET | `/datasets`, `/datasets/{id}` | 업로드(CSV/XLSX/Parquet), 조회, 역할 수정(PATCH) |
| GET | `/datasets/{id}/profile` | 프로파일 |
| POST | `/datasets/{id}/diagnose` | 통계 사전진단 |
| POST | `/advise/pre`, `/config/validate` | 추천, Linter |
| POST/GET/DELETE | `/jobs`, `/jobs/{id}`, `/jobs/{id}/logs` | 학습 제출, 상태, 로그, 취소 |
| GET | `/experiments`, `/experiments/{id}/summary`, `/leaderboard`, `/importance`, `/figures/{name}` | 결과 조회 (figure는 Plotly JSON) |
| POST | `/experiments/{id}/advise/post` | 다음 실험 제안 |
| POST | `/experiments/{id}/predict`, `/whatif`, `/optimize`, `/capability-sim` | 예측, 최적화 |
| POST | `/experiments/compare` | 실험·모델 통계 비교 |
| POST | `/experiments/{id}/report?format=html\|md\|json\|xlsx` | 보고서 |
| POST | `/stats/{test}` | omt_stats 함수 직접 호출 (t, anova, chi2, capability 등) |

- 네트워크 공유 모드(`--host 0.0.0.0`)에서는 Bearer 토큰을 필수로 한다 (`OMT_AUTOML_TOKEN`).
- Swagger UI 정적 자산을 로컬에서 제공한다 (FastAPI 기본값은 CDN).

### 10.2 MCP 서버 (`python -m omt_automl mcp`, stdio, `mcp` Python SDK)
- **도구**: `list_datasets`, `profile_dataset`, `diagnose_dataset`, `recommend_config`, `validate_config`, `start_training`, `get_job_status`, `get_experiment_summary`, `suggest_next_experiment`, `compare_experiments`, `predict`, `run_whatif`, `optimize_conditions`, `run_stat_test`, `generate_report`
- **리소스**: `experiment://{id}/summary`, `dataset://{id}/profile`
- **프롬프트**: `analyze_experiment`, `plan_next_experiment`
- 도구 구현은 REST와 같은 서비스 계층 함수를 호출한다 (중복 로직 금지).

### 10.3 LLM 어댑터 (선택, 기본 비활성)
- OpenAI 호환 Chat Completions HTTP 클라이언트. `policy.yaml`의 `llm.enabled / base_url / model / api_key_env / timeout`로 설정하며 사내 vLLM·Ollama 등을 대상으로 한다.
- **개인정보 수준**: `none` / `summary`(기본, 집계 통계만) / `sample`(마스킹한 n행).
- **용도**: 보고서 문장 보강, "이 파라미터를 왜 추천했나" Q&A, 다음 실험 제안 초안.
- **가드레일**: LLM이 제안한 config는 반드시 스키마 검증과 Linter를 통과해야 실행할 수 있고, UI에 "AI 제안"으로 구분 표시한다.

---

## 11. 폐쇄망 설치·배포

### 11.1 인터넷 PC (같은 OS, Python 3.12 x64) — `offline/build_wheelhouse.ps1`
1. `git clone --branch <확정 태그> https://github.com/autogluon/autogluon.git offline/src/autogluon`
2. `automl/pyproject.toml` 기준으로 잠금 파일 생성: `uv pip compile automl/pyproject.toml -o offline/requirements-automl.lock.txt --python-version 3.12 --python-platform windows`
3. wheel 수집: `pip download -r offline/requirements-automl.lock.txt -d offline/wheelhouse --only-binary=:all: --platform win_amd64 --python-version 3.12` (torch는 CPU 또는 CUDA 인덱스 중 결정)
4. 소스 설치용 빌드 도구(setuptools, wheel)도 wheelhouse에 포함
5. 메인 앱 의존성 wheel도 함께 수집 (현재 `.venv` 기준으로 고정)
6. (정책상 허용한 경우만) 파운데이션 모델 가중치: `huggingface_hub.snapshot_download`로 `offline/hf_cache`에 수집
7. MathJax, Swagger UI 정적 자산, uv 실행 파일 수집
8. `pip-licenses`로 `THIRD_PARTY_LICENSES.md` 생성

### 11.2 폐쇄망 — `offline/install_offline.ps1`
```powershell
uv venv automl\.venv --python 3.12
uv pip install --python automl\.venv\Scripts\python.exe --no-index --find-links offline\wheelhouse -r offline\requirements-automl.lock.txt
# (소스 설치를 택한 경우) common -> core -> features -> tabular 순서
uv pip install --python automl\.venv\Scripts\python.exe --no-index --find-links offline\wheelhouse -e offline\src\autogluon\common -e offline\src\autogluon\core -e offline\src\autogluon\features -e offline\src\autogluon\tabular
uv pip install --python automl\.venv\Scripts\python.exe -e packages\omt_stats -e automl
uv pip install --python .venv\Scripts\python.exe -e packages\omt_stats
automl\.venv\Scripts\python.exe offline\verify_install.py
```
- 환경변수: `HF_HUB_OFFLINE=1`, `HF_HOME=<로컬 캐시>`, `RAY_USAGE_STATS_ENABLED=0`
- `verify_install.py`: 이진·다중·회귀 합성 데이터를 각각 60초로 학습 → 리더보드 출력 → 보고서 생성 → HTML에 외부 URL이 없는지 검사

### 11.3 라이선스 정책 (`policy.yaml`)
- AutoGluon 본체와 주요 의존성(LightGBM, CatBoost, XGBoost, PyTorch, FastAI, scikit-learn, Ray)은 Apache-2.0/MIT/BSD 계열이다.
- **파운데이션 모델**(TabPFN 계열, TabICL, Mitra 등)은 모델과 버전마다 라이선스가 다르다. 특히 일부 TabPFN 버전과 `noncommercial` 계열 preset은 상업 이용이 제한된다. 따라서 **기본값은 차단**으로 두고, 법무 확인 뒤 `allowed_model_types`에 명시적으로 추가한다.
- `capabilities.py`는 런타임에 조회한 preset과 모델 키를 정책과 교차 검증하고, 차단 항목은 UI에 노출하지 않는다.
- 저장된 모델은 AutoGluon과 Python 버전이 같아야 다시 불러올 수 있으므로, registry에 버전을 기록하고 불일치하면 로드를 차단하고 안내한다.

---

## 12. Dash UI 통합 상세

### 12.1 `app.py` 수정
- `NAV_GROUPS`에 추가:
  `("머신러닝 (AutoML)", [("/automl","🤖","AutoML 통합 분석"), ("/automl/experiments","🗂️","실험 관리·비교"), ("/automl/predict","🔮","예측·최적화")])`
- 세션 공유 Store 추가: `dcc.Store(id='app-handoff-store', storage_type='session')`
- MathJax를 `assets/vendor`의 로컬 경로로 바꾼다.

### 12.2 `/automl` 마법사 (컴포넌트 ID 접두사 `aml-`)
| 단계 | 구성 |
|---|---|
| 1. 데이터 | `dcc.Upload` (50MB 이하, 초과 시 `dash-uploader`), **샘플 불러오기** 버튼 2개 (분류/회귀), 미리보기 `dash_table.DataTable` (100행), 컬럼 역할·타입 편집 표 (드롭다운 셀) |
| 2. 통계 진단 | 품질 점수 카드, 경고 목록 (critical은 확인 체크 필수), 타깃 분석 그래프, 특성 스크리닝 표 (정렬, p/q/효과크기), 각 행의 "기존 페이지에서 자세히" 링크 (handoff로 데이터 전달) |
| 3. 학습 설정 | 탭 (간편/표준/전문가). 오른쪽 **Advisor 패널** (추천 카드: 근거, 변경 내용, `[적용]`/`[무시]`), Linter 결과, 예상 시간·메모리, config JSON 가져오기·내보내기 |
| 4. 학습 모니터링 | 진행률 바, 단계, 경과/제한 시간, 실시간 모델 표 (`live_models`), 로그 꼬리 보기, 취소 버튼 (`dcc.Interval` 2초, 완료 시 비활성화) |
| 5. 결과 | 탭: 요약 / 리더보드 / 성능 / 인자 영향 / 통계 검정 / 다음 실험 제안 / 보고서 다운로드 |

- 상태는 `dcc.Store(id='aml-state', storage_type='session')`에 `{dataset_id, exp_id, step}`로 보관한다. 큰 데이터는 서버(엔진)에 두고 ID만 전달한다.
- 엔진 미설치 또는 서비스 연결 실패 시 페이지가 깨지지 않게 하고, 설치 안내 카드를 보여 준다.

### 12.3 `/automl/experiments` (`amlx-`)
실험 목록 (이름, 문제 유형, 지표, 점수, 상태, 날짜, 부모 실험), 다중 선택 → 통계 비교 / config diff, "이 설정으로 재실험", 삭제와 디스크 정리 (`delete_models(models_to_keep='best')`).

### 12.4 `/automl/predict` (`amlp-`)
실험 선택 → 배치 예측 (파일 업로드 → 예측값, 확률, 구간 CSV 다운로드), What-if 슬라이더, 역설계 폼과 후보 표, 예측 Cpk, "DOE로 확인 실험 설계" 버튼.

### 12.5 기존 페이지 연동 (handoff)
- `common/handoff.py` 스키마: `{"target_page": "/regression", "fields": {"reg-x-data": "...", "reg-y-data": "...", "reg-x-name": "..."}, "source": "automl:<exp_id>"}`
- 1차 대상 페이지: `/regression`, `/anova`, `/2-two-samples-t-test`, `/7-capability-analysis`, `/1-3-outlier-test`, `/proportion-test`, `/doe`
- 각 페이지에 "handoff Store에 내 경로 데이터가 있으면 입력란을 채우고 Store를 비우는" 콜백 1개만 추가한다 (기존 로직은 수정하지 않음).

### 12.6 도구 선택기 (`0_Tool_Selector.py`)
- `TOOLS['automl']` 추가: link `/automl`, 키워드 `머신러닝, ml, automl, 예측, 분류, 불량 예측, 모델, 인공지능, ai, 다변량, 여러 인자`, related `['regression', 'doe']`
- `NODES['relation']`에 "여러 인자로 결과(수치/합격·불량) 예측" 옵션 추가

---

## 13. 단계별 실행 계획

> 각 Phase는 **완료 기준(DoD)을 만족해야** 다음으로 넘어간다. 규모: S(작음) / M(중간) / L(큼).

### Phase 0 — 환경·호환성·정책 기반 [M]
- [ ] AutoGluon 최신 안정 태그를 확정하고 고정 (Python 3.12 지원 확인)
- [ ] `automl/` uv 프로젝트 생성: 의존성 `autogluon.tabular[all]`(정책에 맞게 extras 조정), `fastapi`, `uvicorn`, `pydantic-settings`, `jinja2`, `openpyxl`, `pyarrow`, `psutil`, `mcp`, `httpx`
- [ ] 메인 `.venv`: `requirements.txt`를 실제 설치 버전으로 동기화하고 `html2image`, `openpyxl`, `httpx`, `pyarrow`, `dash-uploader` 반영 여부 결정
- [ ] `policy.yaml` 초안 (허용 preset·모델, 리소스, LLM off)
- [ ] `.gitignore`에 `automl_workspace/`, `automl/.venv/`, `offline/wheelhouse/`, `offline/hf_cache/` 추가
- [ ] MathJax 로컬화
- **DoD**: `automl\.venv`에서 이진·다중·회귀 60초 학습 성공, 기존 앱이 정상 실행됨, 라이선스 목록 생성

### Phase 1 — `omt_stats` 순수 통계 패키지 [M]
- [ ] §4의 모듈을 구현한다. 기존 페이지의 계산식(Grubbs, Cpk의 c4 보정, Nelson 규칙 등)을 **그대로 옮겨** 결과를 일치시킨다.
- [ ] pandas 2.x와 3.x에서 모두 동작하는 코드로 작성 (numpy·scipy 중심)
- [ ] 골든 테스트: 각 페이지 기본 예제 데이터로 기존 콜백과 새 함수의 수치를 비교 (소수 6자리)
- **DoD**: pytest 통과, 두 venv에 editable 설치 성공. (기존 페이지 리팩토링은 Phase 9 선택 작업)

### Phase 2 — 엔진 코어: 데이터·진단·학습·레지스트리·CLI [L]
- [ ] `schemas.py`, `settings.py`, `data/store.py`, `data/profiler.py`
- [ ] `diagnosis/stat_bridge.py` (§3 ②의 항목 전부)
- [ ] `training/splitter.py`, `config_builder.py`, `trainer.py` (로그 파싱, `status.json`), `capabilities.py`
- [ ] `evaluation/metrics.py` (Bootstrap CI), `registry.py`, `jobs.py`
- [ ] CLI: `python -m omt_automl cli profile|diagnose|train|status|report --json`
- [ ] `sample_data/automl/make_samples.py`: 분류 데이터 약 2,000행 (불량률 약 8%, lot 그룹, 시간 컬럼, **의도적 누수 컬럼** 1개), 회귀 데이터 약 1,000행 (비선형 + 교호작용, 규격 포함)
- **DoD**: CLI만으로 두 샘플 데이터의 진단 → 학습 → 평가가 끝까지 실행되고, 누수 컬럼이 진단에서 critical로 탐지됨

### Phase 3 — 튜닝 Advisor [L]
- [ ] `rules_pre.py` (R01~R22), `rules_post.py` (Q01~Q12), `linter.py`, `cost_model.py`, `search_spaces.py`, `engine.py` (accept/reject 이력과 config 병합, diff)
- [ ] 규칙은 **데이터 주도 등록 방식** (데코레이터 레지스트리)으로 만들고, 규칙마다 단위 테스트를 둔다
- [ ] 비용 모델: 처음에는 휴리스틱 (행 × 열 × 모델 수 × fold) → 실제 실행 기록으로 보정 (registry 통계)
- **DoD**: 샘플 데이터에서 R03, R07, R08, R09가 발동, Linter 오류 사례 테스트 10개 이상 통과, 사후 제안을 적용해 재실험 계보가 기록됨

### Phase 4 — 해석·비교·최적화 [M]
- [ ] `explain/importance.py`, `pdp.py`, (선택) `shap_optional.py`
- [ ] `evaluation/compare.py` (McNemar, Paired, Bootstrap 차이, TOST, OOF 기반 비교)
- [ ] `evaluation/figures.py` (§7의 전체 그래프)
- [ ] `optimize/whatif.py`, `inverse.py`, `capability_sim.py`
- **DoD**: 샘플 회귀 데이터에서 역설계 후보가 학습 범위 안에 있고, 예측 Cpk가 계산됨, 비교 검정 결과가 omt_stats 단독 계산과 일치

### Phase 5 — 보고서 [M]
- [ ] `narrator.py` (지표별 해석 규칙표 포함), `builder.py`, Jinja2 템플릿
- [ ] HTML 단일 파일 (외부 URL 0개), MD, JSON, XLSX
- **DoD**: 오프라인 PC에서 HTML이 깨지지 않음 (테스트로 `http` 참조 검사), 10장 구성 충족, 한국어 문장 자동 생성

### Phase 6 — 서비스 API [M]
- [ ] FastAPI 라우터 (§10.1), 토큰 인증 옵션, 로컬 Swagger 자산, 예측기 LRU 캐시, 작업 큐
- [ ] `common/automl_client.py` (메인 앱 쪽): `ensure_service()`, 타임아웃, 한국어 오류 메시지
- **DoD**: TestClient 기반 API 테스트 통과, 학습 중에도 다른 API가 응답 (< 500 ms)

### Phase 7 — Dash UI 통합 [L]
- [ ] `common/ui.py`, `common/report_html.py`, `assets/automl.css` (다크 모드 대응)
- [ ] 페이지 3종 (§12.2~12.4), `app.py` 내비게이션, 도구 선택기 항목
- [ ] handoff 콜백을 1차 대상 페이지 7개에 추가
- **DoD**: 샘플 데이터로 업로드부터 보고서 다운로드까지 마우스로 완주, 라이트/다크 모두 가독성 확인, 엔진이 꺼져 있을 때 안내 카드 표시

### Phase 8 — 외부 AI 연동 [M]
- [ ] `mcp_server.py` (§10.2), `llm/provider.py`, `privacy.py`, `assist.py`
- [ ] UI: "AI 보강" 토글 (정책에서 허용할 때만 노출), AI 생성 문구 구분 표시
- [ ] `docs/automl/mcp.md`: Antigravity 등 MCP 클라이언트 등록 예시
- **DoD**: MCP 클라이언트에서 "샘플 데이터 진단 → 추천 → 학습 → 요약" 대화 흐름 성공, LLM이 꺼져 있어도 모든 기능 정상

### Phase 9 — 패키징·문서·고도화 [M]
- [ ] `offline/` 스크립트 3종과 폐쇄망 리허설 (네트워크를 끊은 PC 또는 VM)
- [ ] README에 AutoML 섹션 추가, 사용자 가이드, 운영 가이드 (디스크 정리, 버전 업그레이드)
- [ ] (선택) 기존 16개 페이지 계산 로직을 `omt_stats` 호출로 리팩토링 (골든 테스트로 보호)
- [ ] (선택) 학습 곡선 기반 데이터 충분성 분석, SHAP, 시계열(autogluon.timeseries) 확장 검토
- **DoD**: 폐쇄망 리허설에서 `install_offline.ps1` → `verify_install.py` → 앱 완주 성공

```mermaid
flowchart LR
    P0["P0 환경·정책"] --> P1["P1 omt_stats"] --> P2["P2 엔진 코어"]
    P2 --> P3["P3 Advisor"]
    P2 --> P4["P4 해석·최적화"]
    P3 --> P5["P5 보고서"]
    P4 --> P5
    P2 --> P6["P6 서비스 API"]
    P5 --> P7["P7 Dash UI"]
    P6 --> P7
    P6 --> P8["P8 외부 AI"]
    P7 --> P9["P9 패키징·문서"]
    P8 --> P9
```

---

## 14. 테스트 전략

| 계층 | 도구 | 내용 |
|---|---|---|
| omt_stats | pytest | 골든 테스트 (기존 페이지 수치), scipy 기준값 비교 |
| 엔진 단위 | pytest | profiler 타입 추론, 규칙별 발동 조건, Linter, config_builder 변환, 보고서 외부 URL 검사 |
| 엔진 통합 | pytest `-m slow` | 샘플 데이터 3종을 60~120초 학습해 산출물 존재와 스키마 검증 |
| API | FastAPI TestClient | 전체 엔드포인트, 인증, 동시 요청 |
| MCP | 도구 함수 직접 호출 | 입력 스키마와 응답 형식 |
| Dash | import 스모크 (`python -c "import app"`), 콜백 함수 직접 호출 테스트 | 엔진 미기동 시 안내 동작 |
| 폐쇄망 | 리허설 | 네트워크 차단 상태에서 설치부터 완주까지 |

---

## 15. 리스크와 대응

| 리스크 | 영향 | 대응 |
|---|---|---|
| AutoGluon과 메인 venv 의존성 충돌 | 설치 실패 | 별도 venv와 서비스 분리 (본 설계) |
| 파운데이션 모델 라이선스 | 법적 위험 | 정책 기본 차단, 허용 목록 방식, 라이선스 보고서 |
| 학습 자원 고갈 | PC 멈춤 | 동시 실행 1, `max_memory_ratio`, `num_cpus` 제한, 취소 기능 |
| 디스크 증가 (bagging 모델) | 저장 공간 부족 | `save_space`, 최고 모델만 유지 옵션, 정리 UI, 용량 표시 |
| 모델 버전 비호환 | 재사용 불가 | 버전 기록, 로드 전 검사, 재학습 안내 |
| pickle 로드 보안 | 임의 코드 실행 | workspace 내부 경로만 로드, 외부 모델 업로드 금지 |
| 누수와 잘못된 분할 | 과대평가된 성능 | 진단 critical + 그룹/시간 분할 Advisor + 보고서 경고 |
| ML 결과를 인과로 오해 | 잘못된 의사결정 | 보고서 "한계" 절, 확인 실험(DOE) 연결 |
| LLM 환각 | 잘못된 수치 보고 | 수치는 `summary.json`에서만 인용, AI 문구 구분, config는 Linter 필수 |
| CDN 의존 잔존 | 폐쇄망에서 화면 깨짐 | 자동 테스트로 외부 URL 검출 |

---

## 16. 구현 AI 작업 규칙 (반드시 준수)

1. **언어**: 코드 주석, docstring, UI 문구, 오류 메시지는 모두 **한국어**로 작성한다.
2. **환경**: uv를 사용한다. 메인 앱은 `.venv`, 엔진은 `automl/.venv`. 메인 앱 코드에서 `autogluon`을 import 하지 않는다.
3. **시각화**: Plotly만 사용한다. seaborn 스타일은 쓰지 않는다. 불가피하게 matplotlib을 쓸 경우 `koreanize-matplotlib`을 적용한다.
4. **기존 코드 보존**: 기존 페이지의 계산 로직, 주석, docstring을 바꾸지 않는다. 허용된 수정은 handoff 콜백 추가, `app.py` 내비게이션, 도구 선택기 항목뿐이다.
5. **ID 규칙**: 새 페이지 컴포넌트 ID 접두사는 `aml-`, `amlx-`, `amlp-`로 한다 (기존 `reg-`, `anova-` 등과 충돌 방지).
6. **AutoGluon API**: 설치 버전의 실제 시그니처를 확인한 뒤 사용한다. preset과 모델 키는 하드코딩하지 말고 런타임에 조회한다.
7. **지연 import**: 엔진의 `profile`, `diagnose`, `advise` 경로는 autogluon을 import 하지 않는다 (빠른 응답).
8. **스키마 우선**: 모든 입출력은 `schemas.py`의 pydantic 모델을 거치고, `schema_version`을 넣는다.
9. **오프라인**: 런타임 네트워크 호출을 금지한다 (LLM 엔드포인트는 사용자가 설정한 경우만 예외).
10. **Phase마다** DoD 체크리스트와 테스트 결과를 `docs/automl/progress.md`에 기록한다.

---

## 17. 결정이 필요한 사항 (구현 시작 전 확인 권장)

1. **실행 환경**: 개인 PC 단독 사용인가, 사내 서버에 띄워 여러 명이 함께 쓰는가? (인증, 동시 Job, 바인딩 주소)
2. **GPU 유무와 CUDA 버전**: torch wheel 종류(CPU/CUDA)를 정해야 한다.
3. **데이터 규모**: 일반적인 행·열 수 (preset 기본값, 업로드 방식, 메모리 한도)
4. **파운데이션 모델 사용 여부**: 법무 검토 전까지 차단을 유지할 것인가?
5. **외부 AI 대상**: 사내 LLM(OpenAI 호환 엔드포인트) 사용 여부, MCP 클라이언트 종류
6. **기존 페이지 리팩토링 범위**: `omt_stats`로 전면 이전할지 (Phase 9), 신규 기능만 사용할지
7. **시계열 예측 필요 여부**: 필요하면 `autogluon.timeseries`를 별도 확장 Phase로 추가
