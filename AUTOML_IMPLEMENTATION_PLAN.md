# Open Minitab × AutoGluon 통합 상세 실행 계획서 (구현 AI 전달용 최종본)

> **대상 프로젝트**: `c:\python\open_minitab` (Python Dash 기반 통계·품질 분석 웹 워크스페이스)
> **목표**: 기존 Minitab 통계 분석 기능과 **AutoGluon 기반 AutoML(분류·회귀)**을 하나의 흐름으로 통합하여, **통계 사전진단 → 엔지니어 맞춤형 튜닝 가이드(Advisor) → 모델 학습(CPU/GPU 자동 전환) → 통계적 사후검증·해석 → 공정 조건 최적화 → 오프라인 보고서 생성**까지 수행하는 엔터프라이즈 솔루션을 구축한다.

---

## 0. 확정된 핵심 요구사항 및 설계 반영 요약 (필독)

구현 AI는 아래 5가지 확정 조건을 **최우선 설계 제약**으로 삼아 코드를 작성해야 한다.

| 번호 | 사용자 확정 요구사항 | 아키텍처 및 구현 반영 방식 |
| :--- | :--- | :--- |
| **1. 운영 환경** | **사내 서버에서 여러 명이 동시 접속**하여 사용 (**FastAPI 기반**) | • **FastAPI + Uvicorn(ASGI)**을 메인 멀티유저 서버로 구성하고, FastAPI 기본 내장 `WSGIMiddleware`로 기존 Dash 앱을 단일 포트에 통합 마운트 (개발용 서버의 동시접속 한계 해결)<br>• SQLite(WAL 모드) 기반 실험 레지스트리 및 **비동기(`async`) FIFO 학습 Job 큐** 구현<br>• 한 사용자의 학습이 다른 사용자의 웹 화면을 멈추게 하지 않도록 **별도 워커 서브프로세스 분리 + CPU 코어 할당 상한(기본 60~75%)** 적용 |
| **2. 연산 장치 (CPU/GPU)** | 기본은 **CPU** 사용, 서버에 **NVIDIA GPU(CUDA)**가 있을 수 있음. **자동 인식 + 사용자 체크 활성화 + GPU 불가 시 CPU로 자동 변경(Fallback)** | • **3단계 GPU 제어기(`device_manager.py`)** 구현:<br>  ① **자동 감지**: `torch.cuda.is_available()`, 디바이스명, 여유 VRAM을 확인해 UI에 실시간 상태 배지 표시<br>  ② **사용자 선택**: `[자동(권장) / GPU(CUDA) 사용 / CPU만 사용]` 선택 제공<br>  ③ **안전 폴백(Fallback)**: 사용자가 GPU를 선택했더라도 학습 직전 실제 텐서 할당 테스트 실패 시 또는 학습 중 CUDA/VRAM 오류 발생 시 **죽지 않고 즉시 CPU(`num_gpus=0`)로 전환해 학습을 끝까지 완료**하고 결과에 안내 배너 표시 |
| **3. 데이터 규모** | **수천 줄 ~ 수만 줄** (1,000 ~ 100,000행 내외, 가변적) | • 행 수에 따른 **3단계 자동 적응형 파이프라인(Adaptive Tiering)** 적용:<br>  - 소형(< 5천 행): 과적합 방지 중심 (`best_quality`, 5~8 fold bagging)<br>  - 중형(5천~5만 행): 정확도·속도 균형 (`high_quality`, dynamic stacking)<br>  - 대형(5만 행 이상): 메모리 보호 (`good_quality`, 느린 모델 제외, 통계 진단·PDP 계산 시 층화 샘플링 병행으로 UI 응답 2초 이내 유지) |
| **4. 대기업 폐쇄망 & 라이선스 & 배포** | **한국 대기업 내부(폐쇄망)** 사용. **상업적 사용 100% 가능**해야 함. **설치는 `pip` 수준만 가능**하며 나머지는 **코드로 구현해 폴더 복사(Copy)만으로 이전** | • **순수 폴더 복사형 아키텍처**: 별도 사내 패키지 빌드(`pip install -e packages/...`)나 외부 서버(Redis, Celery, Docker) 구성을 **일절 사용하지 않음**. 공개 패키지(`fastapi`, `uvicorn`, `autogluon.tabular` 등)만 `pip`로 설치하고 프로젝트 폴더를 복사하면 즉시 실행됨<br>• **FastAPI(`server.py` / `app.py`)**와 표준 `multiprocessing`/`subprocess`만으로 비동기 멀티유저 API, Swagger 문서(`/api/docs`), 백그라운드 학습 큐를 모두 구현<br>• **상업용 라이선스 화이트리스트**: Apache-2.0 / MIT / BSD-3 모델(GBM, CAT, XGB, RF, XT, NN_TORCH, FASTAI, LR, KNN)만 허용하고, 상업 제한 소지가 있는 모델(TabPFN 등)과 `noncommercial` 프리셋은 코드에서 원천 차단 |
| **5. 외부 AI (LLM) 연동** | **LLM 없이도 100% 동작**해야 함. **1차 평가에서는 Gemini API**를 붙여 테스트하고, **추후 사내 LLM**으로 교체 예정 | • **결정적 규칙 기반 엔진(Rule-based Advisor & Narrator)**을 기본 내장하여 LLM이 꺼져 있어도 모든 추천·해석·보고서가 완성됨<br>• **플러그형 LLM 어댑터(`omt_automl/llm/`)**: `off`(기본) / `gemini`(1차 평가용, REST 직접 호출로 별도 무거운 SDK 불필요) / `internal`(사내 OpenAI 호환 엔드포인트) 3가지 모드를 UI 및 설정 파일(`config/llm_config.json`)에서 즉시 전환 가능 |

---

## 1. 시스템 아키텍처 (폐쇄망 폴더 복사 & 멀티유저 대응)

별도의 복잡한 마이크로서비스 인프라 없이, **단일 프로젝트 폴더 복사 + 단일 명령 실행(`python app.py`)**만으로 웹 UI, 통계 분석, AutoML 백그라운드 워커, REST API가 모두 동작하는 구조다.

```mermaid
flowchart TB
    subgraph Users["사내망 다중 사용자 (웹 브라우저 / 외부 AI)"]
        U1["엔지니어 A (통계/DOE 분석)"]
        U2["엔지니어 B (AutoML 학습 요청)"]
        U3["엔지니어 C (실험 조회/What-if)"]
        AI["외부 AI / Gemini API / 추후 사내 LLM"]
    end

    subgraph AppProcess["메인 서버 프로세스: FastAPI + Uvicorn (ASGI 멀티유저 서버)"]
        API["FastAPI 비동기 라우터\n(/api/automl/*, /api/docs)"]
        UI_STAT["기존 Dash 통계 페이지 16종\n(WSGIMiddleware 마운트)"]
        UI_AML["신규 Dash AutoML 페이지 3종\n(/automl, /experiments, /predict)"]
        QM["멀티유저 비동기 Job 큐 매니저\n(SQLite WAL + asyncio/워커 감시)"]
        CORE["omt_automl & omt_stats 코어 모듈\n(사전진단, Advisor, 디바이스 감지, 보고서)"]
    end

    subgraph WorkerProcess["격리된 학습 서브프로세스 (Job Worker)"]
        DEV["GPU/CPU 프리플라이트 검사기\n(실패 시 CPU 자동 폴백)"]
        AG["AutoGluon TabularPredictor\n(CPU 코어/메모리 상한 적용)"]
    end

    subgraph Storage["로컬 파일시스템 (automl_workspace/)"]
        DB[("registry.sqlite3\n(실험·큐 상태·사용자 메타데이터)")]
        DS[("datasets/<id>/\n(data.parquet, diagnosis.json)")]
        EXP[("experiments/<id>/\n(config.json, status.json, train.log, model/, report.html)")]
    end

    U1 --> UI_STAT
    U2 & U3 --> UI_AML
    UI_AML --> CORE
    UI_AML --> QM
    AI <-->|REST / LLM 어댑터| API
    CORE <-->|선택적 호출: Gemini / 사내 LLM| AI
    API --> CORE
    QM --> DB
    QM ==>|subprocess.Popen (큐 순서대로 1~N개)| WorkerProcess
    DEV --> AG
    AG --> EXP
    CORE --> DS & EXP
```

### 1.1 왜 FastAPI + Uvicorn 통합 구조가 사내 멀티유저 & 폐쇄망에 최적인가?
1. **기존 Flask 개발 서버의 한계 극복 (진정한 멀티유저 동시 접속 지원)**:
   - 현재 프로젝트(`app.py`)는 Dash 기본 내장 Flask(Werkzeug) 개발 서버로 되어 있어 단일 스레드/개발용 한계가 있다.
   - 이를 **FastAPI + Uvicorn (상용 ASGI 비동기 서버)**을 최상위 서버로 두고, FastAPI 표준 내장 `WSGIMiddleware`(`from fastapi.middleware.wsgi import WSGIMiddleware`)로 기존 Dash 앱(`app.server`)을 `/`에 마운트하면, **단 하나의 포트(8050)**에서:
     - `/api/automl/*`, `/api/docs` → **FastAPI 비동기(`async def`) 엔드포인트**가 고속 처리하고,
     - `/`, `/doe`, `/automl` 등 웹 화면 → **기존 Dash 앱**이 코드 변경 없이 그대로 동작한다!
2. **설치 단순성 (`pip` + 폴더 복사)**:
   - `fastapi`와 `uvicorn`은 표준 `pip` 패키지이므로 외부망 PC에서 `pip download`로 받아온 wheel 폴더(`wheelhouse/`)에 함께 넣으면 끝난다.
   - 사내 서버에서는 `pip install --no-index --find-links ./wheelhouse -r requirements.txt` 한 줄만 실행하고 프로젝트 폴더를 복사하면 즉시 실행된다.
3. **멀티유저 안정성 (비동기 API + 서브프로세스 격리)**:
   - 여러 엔지니어가 동시에 접속해 상태를 폴링하거나 파일을 올리는 요청은 FastAPI가 논블로킹으로 처리하고, 무거운 AutoGluon 학습은 **독립 서브프로세스(`python -m omt_automl.worker --exp-id ...`)**에서 실행된다.
   - 따라서 엔지니어 B가 수만 줄 데이터를 학습시키는 동안에도 엔지니어 A와 C는 화면 멈춤 없이 공정능력 분석, DOE, 기존 실험 조회를 쾌적하게 사용할 수 있다.

```python
# app.py (또는 server.py) FastAPI + Dash 단일 포트 통합 핵심 패턴
from fastapi import FastAPI
from fastapi.middleware.wsgi import WSGIMiddleware
import uvicorn
from omt_automl.fastapi_router import router as automl_router

# 1. 최상위 FastAPI 앱 생성 및 비동기 AutoML API 라우터 등록
fastapi_app = FastAPI(title="Open Minitab & AutoML API", docs_url="/api/docs")
fastapi_app.include_router(automl_router, prefix="/api/automl")

# 2. 기존 Dash(Flask WSGI) 앱을 루트('/')에 마운트
fastapi_app.mount("/", WSGIMiddleware(app.server))

if __name__ == "__main__":
    # 멀티유저 접속을 위해 0.0.0.0 바인딩 및 Uvicorn ASGI 서버로 구동
    uvicorn.run(fastapi_app, host="0.0.0.0", port=get_port(), log_level="info")
```

---

## 2. 디렉토리 및 모듈 구조 (순수 파이썬 패키지 구조)

설치형 로컬 패키지를 따로 만들지 않고, 프로젝트 루트 아래에 `omt_stats/`와 `omt_automl/` 폴더를 두어 **파일 복사만으로 즉시 `import` 되도록** 구성한다.

```text
open_minitab/
├── app.py                              # [수정] FastAPI + Uvicorn ASGI 통합 서버 구동, 사이드바에 AutoML 메뉴 추가, 호스트 0.0.0.0 지원
├── requirements.txt                    # [수정] 기존 패키지 + fastapi, uvicorn, autogluon.tabular 등 오프라인 설치 목록
├── AUTOML_IMPLEMENTATION_PLAN.md       # 본 실행 계획서 (구현 AI 참조용)
├── config/
│   ├── policy.json                     # 상업용 허용 모델 목록, 멀티유저 리소스 상한(CPU/RAM/동시 Job), 데이터 행 수 기준
│   └── llm_config.json                 # LLM 설정 (mode: "off" | "gemini" | "internal", 엔드포인트, 모델명, 프라이버시 수준)
├── omt_stats/                          # [신규] 순수 통계 계산 모듈 (Dash 의존성 없음, 통계 페이지·AutoML 공용)
│   ├── __init__.py
│   ├── descriptive.py                  # 기술통계, 왜도, 첨도, 결측·중복·상수열 프로파일링
│   ├── normality_outlier.py            # Shapiro-Wilk, Anderson-Darling, 반복적 Grubbs 이상점, IQR
│   ├── hypothesis.py                   # t-검정, Welch, ANOVA, Kruskal-Wallis, Mann-Whitney, Paired 검정, McNemar
│   ├── equivalence.py                  # 1-Sample / 2-Sample / Paired TOST 동등성 검정
│   ├── association.py                  # Pearson/Spearman 상관 + BH-FDR 보정, VIF(다중공선성), 카이제곱, Cramér's V
│   ├── quality.py                      # Cp/Cpk/Pp/Ppk, I-MR 관리도 및 Nelson Rules 1~4 (드리프트 탐지)
│   └── bootstrap.py                    # 회귀·분류 평가지표 Bootstrap 95% 신뢰구간 및 모델 간 차이 CI
├── omt_automl/                         # [신규] AutoGluon 기반 통합 AutoML 엔진
│   ├── __init__.py
│   ├── __main__.py                     # CLI 엔트리포인트 (python -m omt_automl ...)
│   ├── schemas.py                      # 데이터셋, 진단, ExperimentConfig, 추천, JobStatus, Summary 데이터 클래스/스키마
│   ├── device_manager.py               # ★ GPU(CUDA) 자동 감지, 프리플라이트 텐서 검증, CPU 자동 폴백(Fallback) 제어기
│   ├── data_store.py                   # 업로드 파일(CSV/Excel/클립보드) 파싱, Parquet 변환, 대용량 층화 샘플러
│   ├── profiler.py                     # 컬럼 타입(수치/범주/텍스트/시간) 및 역할(타깃/특성/ID/그룹/시간) 자동 추론
│   ├── stat_diagnosis.py               # omt_stats를 호출해 학습 전 통계 사전진단 및 데이터 품질 점수 산출
│   ├── advisor/
│   │   ├── __init__.py
│   │   ├── pre_rules.py                # 학습 전 튜닝 추천 규칙 22종 (데이터 크기·불균형·이상점·누수·그룹분할 등)
│   │   ├── post_rules.py               # 학습 후 다음 실험 제안 규칙 12종 (과적합·단순화·TOST 동등 모델·특성 제거 등)
│   │   ├── linter.py                   # 엔지니어 입력 파라미터 유효성·모순 검사 및 예상 소요 시간·메모리 추정
│   │   └── search_spaces.py            # 데이터 규모(소/중/대) 및 모델별 하이퍼파라미터 탐색 공간(HPO) 템플릿
│   ├── training/
│   │   ├── splitter.py                 # Random / Stratified / Group(Lot·설비) / Time(시계열 순서) 분할기
│   │   ├── config_builder.py           # ExperimentConfig → AutoGluon fit() 인자 변환기 (라이선스 정책 필터 포함)
│   │   └── worker.py                   # ★ 독립 서브프로세스 학습 실행기 (진행률 로그 파싱, GPU 오류 시 CPU 재시도)
│   ├── evaluation/
│   │   ├── evaluator.py                # 테스트셋 평가, OOF 검증, 모델 간 통계적 유의성 비교(McNemar, Paired, TOST)
│   │   ├── explainer.py                # 순열 변수 중요도(p-value), 1D/2D 부분의존도(PDP/ICE), 외삽 구간 표시
│   │   └── plots.py                    # 모든 진단·성능·해석 차트 생성 (100% Plotly, 라이트/다크 대응)
│   ├── optimization/
│   │   ├── whatif.py                   # 실시간 What-if 시뮬레이터 (학습된 모델 메모리 캐시 활용)
│   │   └── optimizer.py                # 목표값(최대/최소/타깃) 역설계(Differential Evolution) + 몬테카를로 예측 Cpk
│   ├── reporting/
│   │   ├── narrator.py                 # 규칙 기반 한국어 분석 요약 문장 생성기 (LLM 없이도 완결된 해설 생성)
│   │   └── report_builder.py           # 오프라인 단일 HTML 리포트, Markdown 요약, JSON 요약, Excel 표 생성기
│   ├── registry.py                     # SQLite(WAL) 기반 멀티유저 실험 레지스트리 및 비동기 Job 큐 관리
│   ├── fastapi_router.py               # FastAPI APIRouter 기반 비동기 REST API (/api/automl/*, /api/docs)
│   └── llm/
│       ├── __init__.py
│       ├── base.py                     # 플러그형 LLM 인터페이스 및 데이터 프라이버시 필터(원본 행 전송 차단, 통계 요약만 전달)
│       ├── gemini_provider.py          # ★ 1차 평가용 Google Gemini API 어댑터 (표준 HTTP/REST 기반)
│       ├── internal_provider.py        # ★ 추후 사내 LLM용 OpenAI 호환 API 어댑터 (vLLM, Ollama, 사내 게이트웨이)
│       └── prompts.py                  # 파라미터 튜닝 코칭, 결과 심층 해석, 다음 실험 설계용 한국어 프롬프트 템플릿
├── pages/
│   ├── 0_Tool_Selector.py              # [수정] 분석 도구 선택 가이드에 AutoML 및 개선된 DOE 경로 연결
│   ├── 10_DOE_Analysis.py              # [완료] 플로우차트 기반 실험 설계 마법사 + 쉬운 용어 분석으로 전면 개편
│   ├── 20_AutoML_Workflow.py           # [신규] /automl — 5단계 통합 워크플로우 (데이터→통계진단→튜닝Advisor→학습→결과·보고서)
│   ├── 21_AutoML_Experiments.py        # [신규] /automl/experiments — 사내 멀티유저 실험 목록·비교·큐 현황·모델 정리
│   └── 22_AutoML_Predict_Optimize.py   # [신규] /automl/predict — 배치 예측, What-if 슬라이더, 최적 공정 조건 역설계, 예측 Cpk
├── assets/
│   ├── theme.css                       # 기존 테마 스타일
│   ├── tool_selector.css               # 기존 도구 선택기 스타일
│   └── automl.css                      # [신규] AutoML 전용 스타일 (라이트/다크 모드 완벽 호환)
├── sample_data/
│   └── automl_samples.py               # 내장 합성 데이터 생성기 (반도체 수율 회귀 3,000행 / 설비 불량 분류 5,000행)
└── automl_workspace/                   # [런타임 자동 생성, .gitignore 등록]
    ├── registry.sqlite3
    ├── datasets/
    └── experiments/
```

---

## 3. 핵심 요구사항별 상세 설계 명세

### 3.1 [요구사항 2] CPU 기본 + GPU(CUDA) 자동 인식·사용자 선택·안전 폴백 (`omt_automl/device_manager.py`)

엔지니어가 GPU 유무나 드라이버 오류 때문에 학습 실패를 겪지 않도록 **3중 안전장치**를 구현한다.

```python
# omt_automl/device_manager.py 핵심 동작 명세
from dataclasses import dataclass
from typing import Literal, Optional

@dataclass
class DeviceStatus:
    cuda_available: bool           # PyTorch CUDA 사용 가능 여부
    device_count: int              # 감지된 GPU 개수
    device_name: str               # 예: "NVIDIA RTX A4000" 또는 "CPU (16 Cores)"
    free_vram_gb: float            # 여유 VRAM (GB)
    total_vram_gb: float           # 전체 VRAM (GB)
    recommended_mode: Literal["gpu", "cpu"]
    status_badge_text: str         # UI 표시용 한국어 상태 문구
    fallback_reason: Optional[str] = None
```

1. **자동 감지 (`detect_device_status()`)**:
   - `torch`가 설치되어 있고 `torch.cuda.is_available()`가 `True`이면, `torch.cuda.get_device_name(0)`과 `torch.cuda.mem_get_info(0)`으로 여유 VRAM을 확인한다.
   - 여유 VRAM이 최소 기준(기본 `1.5 GB`) 이상일 때만 `recommended_mode = "gpu"`로 판정한다.
2. **UI 체크박스 및 선택 옵션 (`pages/20_AutoML_Workflow.py`)**:
   - 학습 설정 패널 상단에 실시간 하드웨어 배지를 표시한다:
     - GPU 감지 시: `🟢 CUDA GPU 감지됨: NVIDIA ... (여유 VRAM 14.2GB)` + 체크박스 `[✓] GPU(CUDA) 가속 활성화 (권장)` (기본 체크됨)
     - GPU 미감지 시: `⚪ GPU 미감지 — CPU 멀티코어 모드로 작동합니다` + 체크박스 `[ ] GPU(CUDA) 가속 활성화` (비활성 또는 선택 시 안내)
   - 세부 라디오 옵션: `자동 감지(권장)` / `GPU(CUDA) 사용 요청` / `CPU만 사용`
3. **프리플라이트 검사 & 런타임 자동 폴백 (`resolve_and_verify_device(requested_mode)` + `worker.py`)**:
   - **1차 검증 (학습 시작 직전)**: 사용자가 GPU를 체크했더라도 실제 워커 프로세스에서 `torch.zeros((256, 256), device="cuda") @ torch.ones((256, 256), device="cuda")` 연산을 시험 실행한다.
     - 실패하거나 CUDA가 없거나 여유 VRAM이 부족하면, 즉시 `num_gpus = 0`(CPU)으로 변경하고 `status.json`의 `warnings`에 `"요청하신 GPU(CUDA) 환경을 사용할 수 없어(사유: CUDA 미감지 또는 VRAM 부족) 자동으로 CPU 모드로 전환하여 학습을 진행합니다."`를 기록한다.
   - **2차 검증 (학습 도중 CUDA 에러 방어)**: `TabularPredictor.fit(..., num_gpus=1)` 실행 중 `RuntimeError: CUDA out of memory` 또는 CUDA 관련 예외가 발생하면, `worker.py`가 이를 포착해 즉시 `num_gpus=0`으로 재실행한다.

---

### 3.2 [요구사항 1] 사내 서버 멀티유저 환경 설계 (`omt_automl/registry.py`)

여러 명이 한 서버에 접속해 동시에 사용할 때 발생하는 문제를 해결한다.

1. **작업자 식별 및 실험 격리**:
   - 화면 상단(또는 학습 시작 시)에 간단한 **`작성자 / 엔지니어 이름 (선택: 부서/프로젝트명)`** 입력란을 두고 브라우저 `localStorage`(`dcc.Store(storage_type='local')`)에 기억시킨다.
   - 모든 데이터셋과 실험에는 고유 ID(`exp_20261115_193012_a8f3`)와 `owner` 필드가 기록된다.
   - 실험 관리 페이지(`/automl/experiments`)에서 `[내 실험만 보기]` / `[전체 공유 실험 보기]` 필터를 제공한다.
2. **SQLite WAL 기반 Job 큐 및 리소스 제어 (`config/policy.json`)**:
   - `registry.sqlite3` 연결 시 항상 `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;`을 설정하여 다중 프로세스 동시 읽기·쓰기 충돌을 방지한다.
   - **동시 실행 제어 (`max_concurrent_jobs`, 기본값 `1`)**:
     - 엔지니어 A의 학습이 `running` 중일 때 엔지니어 B가 학습을 누르면 `queued`(대기열 1번) 상태로 등록되고, 화면에 `"⏳ 현재 다른 학습 작업이 진행 중입니다 (대기 순번: 1번). 앞 작업이 끝나면 자동으로 시작됩니다."`가 실시간 표시된다.
   - **CPU 코어 독점 방지**:
     - 서버 전체가 느려지지 않도록 학습 서브프로세스 당 사용할 최대 CPU 코어 비율(`cpu_fraction_per_job`, 기본 `0.7`, 최소 1코어~최대 `os.cpu_count() - 2`코어)을 제한하여 Dash 웹 서버용 코어를 항상 남겨둔다.

---

### 3.3 [요구사항 3] 수천~수만 줄 데이터 규모 대응 (3단계 Adaptive Tiering)

데이터 행 수($N$)와 열 수($P$)에 따라 사전진단과 AutoGluon 학습 전략을 자동으로 최적화한다.

| 구간 | 행 수 ($N$) 기준 | 통계 사전진단 & 시각화 전략 | AutoGluon 기본 추천 설정 (Advisor) |
| :--- | :--- | :--- | :--- |
| **Tier 1 (소형)** | $N < 5,000$ | 전체 행 정밀 계산 (Shapiro/AD 정규성, Grubbs 이상점, 전체 상관행렬) | • Preset: `best_quality`<br>• Bagging: `num_bag_folds=5~8`, `num_bag_sets=2`<br>• Stacking: `num_stack_levels=1`<br>• 시간 예산: 기본 180~300초 |
| **Tier 2 (중형 — 주력)** | $5,000 \le N < 50,000$ | 기술통계·결측·그룹검정은 전체 행 수행, 산점도·PDP/ICE·쌍별 상관은 최대 10,000행 층화 샘플링 병행 | • Preset: `high_quality`<br>• Bagging: `num_bag_folds=5`, `num_bag_sets=1`<br>• `dynamic_stacking='auto'`<br>• 시간 예산: 기본 300~600초 |
| **Tier 3 (대형)** | $N \ge 50,000$ | Parquet 즉시 변환, 무거운 검정·그래프는 15,000행 층화 표본 사용 (원본 건수와 표본 건수 명시) | • Preset: `good_quality` 또는 `medium_quality`<br>• 느린 모델(`KNN` 등) 자동 제외(`excluded_model_types`)<br>• Holdout 검증 옵션 또는 5-fold (stack 0~1)<br>• 메모리 한도(`max_memory_ratio=0.75`) 강제 |

---

### 3.4 [요구사항 4] 상업용 라이선스 준수 및 `pip` + 코드 복사 배포

1. **상업용 허용 모델 화이트리스트 (`config/policy.json`)**:
   - AutoGluon에서 상업적 무료 사용이 100% 검증된 표준 테이블 모델 키만 허용한다:
     - `GBM` (LightGBM, MIT)
     - `CAT` (CatBoost, Apache-2.0)
     - `XGB` (XGBoost, Apache-2.0)
     - `RF` (Random Forest, BSD-3)
     - `XT` (Extra Trees, BSD-3)
     - `KNN` (K-Nearest Neighbors, BSD-3)
     - `LR` (Linear / Logistic Regression, BSD-3)
     - `NN_TORCH` (PyTorch Tabular Neural Net, Apache-2.0 / BSD)
     - `FASTAI` (FastAI Tabular NN, Apache-2.0)
   - **차단 항목**:
     - `presets` 중 `noncommercial`, `extreme` 등 외부 파운데이션 모델 가중치(HuggingFace 온라인 다운로드 필요 또는 TabPFN 상업 제한 라이선스 포함 가능)를 부르는 프리셋은 `config_builder.py`에서 원천 차단한다.
     - 허용 프리셋: `best_quality`, `high_quality`, `good_quality`, `medium_quality`, `optimize_for_deployment`.
2. **폐쇄망 설치 절차 (`pip` 수준)**:
   - 외부망 PC에서 준비할 `requirements.txt`:
     ```text
     dash>=2.14.2
     dash-bootstrap-components>=1.5.0
     fastapi>=0.110.0
     uvicorn>=0.29.0
     pandas>=2.1.0,<2.4.0
     numpy>=1.26.0,<2.0.0
     scipy>=1.11.0
     plotly>=5.18.0
     openpyxl>=3.1.0
     pyarrow>=14.0.0
     psutil>=5.9.0
     html2image>=2.0.4
     autogluon.tabular[all]>=1.1.0
     ```
     *(주의: AutoGluon 안정 버전과의 호환성을 위해 `pandas<2.4`, `numpy<2.0` 범위를 맞춘다. 기존 Open Minitab의 모든 통계 페이지도 이 버전에서 100% 동일하게 작동한다.)*
   - 사내 서버 반입 시:
     1) `wheelhouse/` 폴더와 `open_minitab/` 프로젝트 폴더를 복사한다.
     2) `pip install --no-index --find-links ./wheelhouse -r requirements.txt` 실행.
     3) `python app.py` 실행 → 끝! (별도 빌드나 설정 스크립트 불필요)

---

### 3.5 [요구사항 5] LLM 연동 아키텍처 (오프라인 규칙 기반 + 1차 Gemini API + 추후 사내 LLM)

LLM은 **선택적 강화 계층(Optional Enhancement Layer)**으로 설계한다.

```mermaid
flowchart LR
    DATA["통계 진단 & AutoML 실험 결과\n(summary.json — 수치 요약만 포함, 원본 데이터 제외)"] --> RULE["1. 내장 규칙 기반 엔진\n(Advisor & 한국어 Narrator)\n★ LLM 없이 100% 동작"]
    DATA --> PRIV["프라이버시 필터\n(민감 컬럼명 마스킹 옵션,\n원본 행 전송 절대 금지)"]
    PRIV --> ROUTER{"LLM 모드 선택\n(config/llm_config.json)"}
    ROUTER -->|"mode = off (기본)"| OUT["최종 화면 & 보고서 출력"]
    RULE --> OUT
    ROUTER -->|"mode = gemini (1차 테스트)"| GEM["Gemini API 어댑터\n(generativelanguage.googleapis.com)"]
    ROUTER -->|"mode = internal (추후 사내망)"| INT["사내 LLM 어댑터\n(OpenAI 호환 /v1/chat/completions)"]
    GEM & INT -->|"AI 심층 해설 & 튜닝 조언 추가"| OUT
```

1. **`omt_automl/llm/base.py` (공통 인터페이스 및 보안)**:
   - 외부 AI로 전달되는 페이로드는 오직 `summary.json`(컬럼명, 결측률, 상관계수, 모델 리더보드 점수, 변수 중요도 상위 10개, 설정값)뿐이며, **원본 데이터 행(Raw Rows)은 절대 외부로 전송하지 않는다.**
   - 호출 실패나 타임아웃(기본 15초) 발생 시 예외를 던지지 않고 자동으로 내장 규칙 기반 결과만 반환한다.
2. **`omt_automl/llm/gemini_provider.py` (1차 평가용 Gemini API)**:
   - 별도 패키지 설치 없이 파이썬 표준 `urllib.request` (또는 `requests`)로 Google Gemini REST API를 호출한다:
     - URL: `https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}`
     - 기본 모델: `gemini-2.5-flash` (UI에서 `gemini-2.5-pro` 등 직접 입력·변경 가능)
   - API 키는 환경변수 `GEMINI_API_KEY` 또는 UI의 `[🤖 AI 분석 도우미 설정]` 모달에서 입력받아 사용한다.
3. **`omt_automl/llm/internal_provider.py` (추후 사내 LLM 교체용)**:
   - 사내 LLM 게이트웨이(vLLM, Ollama, LiteLLM 등 OpenAI 호환 엔드포인트)에 `POST {base_url}/chat/completions` 요청을 보낸다.
   - `config/llm_config.json` 예시:
     ```json
     {
       "mode": "gemini",
       "privacy_level": "summary_only",
       "gemini": {
         "api_key_env": "GEMINI_API_KEY",
         "model": "gemini-2.5-flash",
         "temperature": 0.2
       },
       "internal": {
         "base_url": "http://internal-llm.company.co.kr:8000/v1",
         "api_key_env": "INTERNAL_LLM_KEY",
         "model": "company-qwen-72b",
         "custom_headers": {},
         "verify_ssl": false
       }
     }
     ```
4. **LLM이 수행하는 3가지 역할 (켜져 있을 때만 활성화)**:
   - **① 데이터 진단 & 튜닝 코칭**: 규칙 기반 Advisor가 잡아낸 추천 항목들을 종합하여, 엔지니어에게 *"현재 수율 데이터의 왜도가 크고 Lot별 편차가 존재하므로 Group K-Fold와 MAE 지표를 우선 적용하는 것이 유리합니다"*와 같이 맥락을 설명하고 추가 파라미터 조정안을 브리핑한다.
   - **② 학습 결과 심층 해석 & 보고서 총평**: 모델 성능, 상위 중요 인자, PDP 경향, 통계 검정 결과를 엮어 경영진/팀장 보고용 **종합 분석 코멘트(Executive Summary)** 초안을 작성한다.
   - **③ 대화형 Q&A ("이 실험에 대해 물어보기")**: 결과 탭 하단에 간단한 질문 입력창을 두어 *"추론 속도를 2배 빠르게 하려면 어떤 파라미터를 바꿔야 해?"*, *"온도 변수가 중요한 이유가 뭐야?"* 같은 질문에 현재 실험 컨텍스트를 바탕으로 답변한다.

---

### 3.6 [추가 요구사항] 다크 모드(Dark Mode) 글자 안 보임 현상 원인 진단 및 개선 명세

현재 프로젝트를 다크 모드(`.theme-dark`)로 전환했을 때 일부 영역에서 글자가 배경에 묻혀 보이지 않는 원인은 전수 조사 결과 아래 **3가지 구조적 문제** 때문이며, 이를 전면 해결한다.

#### 1) 원인 진단 (Root Causes)
- **원인 A — "밝은 배경 위에 밝은 글씨" (인라인 배경색 누락)**:
  - 기존 `assets/theme.css`는 6가지 배경색(`#f9f9f9`, `#f8f9fa`, `#f0f4f8`, `#eff6ff`, `#ffffff`, `white`)만 다크 모드에서 `#1e293b`로 덮어쓰고 있었다.
  - 그러나 개별 페이지들(`11_SPC`, `12_Variance`, `13_Proportion`, `2_Two_samples_t` 등)에서는 `#f8fafc`, `#e7f1ff`, `#e8f5e9`, `#fff3e0`, `#e9ecef`, `#f0fdf4`, `#f1f5f9` 등 다양한 밝은 파스텔 배경색을 인라인 스타일로 사용했다.
  - 그 결과 다크 모드를 켜면 **박스 배경은 밝은 파스텔색 그대로 남는데**, 박스 안의 `<p>`, `<label>`, `<h4>` 글자는 `.theme-dark .app-content p { color: #cbd5e1 !important; }`(밝은 회백색)로 강제 변경되어 **밝은 배경에 밝은 글씨가 겹쳐 안 보이는 현상**이 발생했다.
- **원인 B — "어두운 배경 위에 어두운 글씨" (인라인 글자색 미변환)**:
  - 배경이 `#1e293b`(어두운 남색)로 전환된 카드 내부에서 `<div>`, `<span>`, `<td>` 등에 인라인으로 `'color': '#333'`, `'#0f172a'`, `'#1e293b'`, `'#475569'`, `'#555'`, `'#0056b3'`, `'#1e40af'` 같은 **어두운 글자색이 직접 하드코딩**되어 있어, 어두운 배경 위에 어두운 글씨가 그대로 찍혀 식별이 불가능했다.
- **원인 C — 컴포넌트 세부 요소 및 Plotly 차트 테마 미연동**:
  - `dcc.Slider`의 눈금 텍스트(`.rc-slider-mark-text`), `<summary>` 태그, 표의 강조 행(`tr[style*="background-color"]`)에 다크 모드 규칙이 빠져 있었고, Plotly 차트가 `app-theme-store`와 연동되지 않아 빈 차트(투명 배경)나 다크 배경 위에서 축/제목 대비가 떨어졌다.

#### 2) 해결 및 구현 지침 (`assets/theme.css`, `assets/automl.css`, 전 페이지 적용)
1. **`assets/theme.css` 전역 다크 모드 오버라이드 완비 (1차 즉시 조치 완료 + 상시 유지)**:
   - 모든 밝은 계열 인라인 배경색(`rgb(248, 250, 252)`, `rgb(231, 241, 255)`, `rgb(232, 245, 233)`, `rgb(255, 243, 224)`, `rgb(233, 236, 239)` 등)을 `.theme-dark`에서 `#1e293b` 배경 + `#f1f5f9` 텍스트로 일괄 전환.
   - 인라인 어두운 텍스트(`#333`, `#555`, `#0f172a`, `#1e293b`, `#475569` 등)를 `#f1f5f9` / `#cbd5e1`로, 어두운 파랑/초록/빨강(`#0056b3`, `#1e40af`, `#166534`, `#DC3545`)을 다크 배경에서도 명도 대비(WCAG AA 4.5:1 이상)가 확보되는 `#60a5fa`, `#4ade80`, `#f87171`로 자동 매핑.
2. **신규 AutoML 페이지 및 공통 컴포넌트 작성 시 인라인 색상 하드코딩 금지**:
   - 신규 구현하는 모든 페이지(`20_AutoML_Workflow.py`, `21_AutoML_Experiments.py`, `22_AutoML_Predict_Optimize.py`)에서는 `style={'backgroundColor': '#f8fafc', 'color': '#333'}` 같은 **인라인 색상 하드코딩을 금지**하고, 반드시 `assets/automl.css`의 시맨틱 클래스(`.aml-card`, `.aml-panel`, `.aml-badge-info`, `.aml-text-muted`)와 CSS 변수(`var(--app-surface)`, `var(--app-surface-sub)`, `var(--app-text)`, `var(--app-text-muted)`, `var(--app-border)`)만 사용한다.
3. **Plotly 차트 라이트/다크 테마 동기화 (`omt_automl/evaluation/plots.py`)**:
   - `app-theme-store`(`'light'` 또는 `'dark'`) 값을 콜백 `Input`으로 받아, 다크 모드일 때는 Plotly 레이아웃에 `template='plotly_dark'`, `paper_bgcolor='#1e293b'`, `plot_bgcolor='#0f172a'`, `font=dict(color='#f1f5f9')`를 적용하는 공통 헬퍼 `apply_chart_theme(fig, theme)`를 구현한다. (단, 다운로드용 HTML/PNG 리포트는 인쇄 가독성을 위해 항상 라이트 테마로 생성한다.)

---

## 4. 엔지니어 맞춤형 하이퍼파라미터 튜닝 Advisor 상세 명세

ML 엔지니어와 현장 엔지니어가 입력 데이터 특성에 맞게 파라미터를 조정할 수 있도록 **학습 전 추천(Pre-Advisor) + 실시간 설정 검증(Linter) + 전문가 탐색공간 편집기 + 학습 후 개선 제안(Post-Advisor)**을 제공한다.

### 4.1 3단계 튜닝 모드 UI
1. **🟢 간편 모드 (Quick)**:
   - `타깃 컬럼`, `분석 목적(예측 정확도 최우선 / 빠른 학습 / 배포 속도 최우선 / 해석 가능한 모델 위주)`, `제한 시간(분)` 3가지만 고르면 나머지 파라미터는 Advisor가 데이터 진단에 맞춰 자동 구성.
2. **🔵 표준 모드 (Standard — 기본)**:
   - **프리셋(`presets`)**, **평가지표(`eval_metric`)**, **검증 전략(Holdout / Stratified K-Fold / Group K-Fold / 시계열 분할)**, **앙상블 강도(`num_bag_folds`, `num_stack_levels`)**, **사용할 알고리즘 체크박스(`GBM`, `CAT`, `XGB`, `RF`, `XT`, `NN_TORCH`, `FASTAI`, `LR`, `KNN`)**, **불균형 보정(`sample_weight`, `calibrate_decision_threshold`)**, **타깃 변환(`none` / `log1p` / `boxcox`)**, **연산 장치(`자동` / `GPU` / `CPU`)**를 직관적인 폼으로 조정.
   - 우측에 **💡 데이터 맞춤 튜닝 추천 카드**가 떠서 `[추천값 일괄 적용]` 또는 항목별 `[적용]` 클릭 시 왼쪽 폼 값이 즉시 바뀌고 변경 이유가 기록됨.
3. **🟣 전문가 모드 (Expert — ML 엔지니어용)**:
   - **HPO 활성화(`hyperparameter_tune_kwargs`)**: 탐색 횟수(`num_trials`), 탐색 알고리즘(`searcher: auto/random/bayes`), 스케줄러(`local`) 설정.
   - **모델별 하이퍼파라미터 & 탐색 공간(Search Space) 편집기**:
     - 데이터 행 수(소/중/대)에 맞춘 추천 탐색 범위를 기본으로 불러오고, 엔지니어가 슬라이더/입력창 또는 JSON으로 수정:
       - `GBM` (LightGBM): `learning_rate` (0.005~0.2, log), `num_leaves` (16~255), `feature_fraction` (0.5~1.0), `min_data_in_leaf` (5~100), `extra_trees` (True/False)
       - `CAT` (CatBoost): `learning_rate` (0.01~0.2), `depth` (4~8), `l2_leaf_reg` (1~10)
       - `XGB` (XGBoost): `learning_rate` (0.01~0.2), `max_depth` (3~10), `colsample_bytree` (0.5~1.0), `subsample` (0.6~1.0), `reg_lambda` (0.1~10)
       - `RF` / `XT`: `max_features` (`sqrt`/`log2`/0.5~1.0), `min_samples_leaf` (1~20)
       - `NN_TORCH` / `FASTAI`: `learning_rate` (1e-4~1e-2), `weight_decay` (1e-6~1e-2), `dropout_prob` (0.0~0.5), `num_epochs`
   - **`ag_args_fit` / `ag_args_ensemble` 세부 제어**: `max_memory_usage_ratio`, `num_cpus`, `num_gpus`, `fold_fitting_strategy`.

### 4.2 데이터 기반 자동 튜닝 규칙 핵심 15선 (`pre_rules.py`)

| 규칙 ID | 감지된 데이터 특성 (통계 사전진단 결과) | 자동 제안하는 파라미터 튜닝 내용 | 엔지니어에게 표시할 근거 문구 예시 |
| :--- | :--- | :--- | :--- |
| **R01** | 표본 수 $N < 2,000$ | `presets='best_quality'`, `num_bag_folds=5~8`, `num_bag_sets=2`, 트리 `min_data_in_leaf` 상향 | "데이터가 1,240행으로 적어 단일 분할 시 운에 따른 점수 변동이 큽니다. 반복 교차검증(Bagging)과 리프 최소 표본 규제를 높여 과적합을 방지합니다." |
| **R02** | 표본 수 $N \ge 50,000$ | `presets='good_quality'`, `excluded_model_types=['KNN']`, `num_stack_levels=0~1` | "데이터가 65,000행으로 커서 거리 계산 기반 모델(KNN)과 다단 스태킹은 메모리·시간을 과도하게 소모합니다." |
| **R03** | 이진 분류 소수 클래스 비율 $< 10\%$ | `eval_metric='average_precision'`(또는 `f1`), `calibrate_decision_threshold=True`, `sample_weight='balance_weight'` | "불량(양성) 비율이 4.2%로 심한 불균형 상태입니다. 단순 정확도(Accuracy) 대신 PR-AUC(average_precision)를 기준으로 학습하고 분류 임계값을 자동 보정합니다." |
| **R04** | 회귀 타깃 양수 & 왜도 $|\text{Skew}| > 1.2$ (정규성 기각) | `target_transform='log1p'` 활성화 제안 | "타깃 변수가 한쪽으로 긴 꼬리 분포(왜도 2.14, p<0.001)입니다. 로그 변환 후 학습하면 극단값에 의한 회귀선 왜곡이 크게 줄어듭니다." |
| **R05** | 회귀 타깃에 Grubbs 이상점 다수 존재 | `eval_metric='mean_absolute_error'` (또는 `pinball_loss`), 이상점 행 확인 요청 | "타깃에 통계적 이상점 7건이 감지되었습니다. 제곱오차(RMSE)는 이상점에 민감하므로 절대오차(MAE) 기준 튜닝을 권장합니다." |
| **R06** | Lot ID / 설비 호기 등 그룹 컬럼 감지 | `split.method='group'`, `groups=그룹컬럼` 지정 | "동일 Lot 데이터가 학습셋과 평가셋에 동시에 들어가면 점수가 부풀려집니다. Lot 단위 그룹 분할을 적용합니다." |
| **R07** | 시간 컬럼 존재 & I-MR 관리도 Nelson 규칙 위반(드리프트) | `split.method='time'` (최신 20%를 테스트셋으로 분리) | "시간 순서에 따라 평균이 이동하는 공정 드리프트가 감지되었습니다. 무작위 분할 대신 시간순 분할을 적용해야 실제 미래 예측력을 평가할 수 있습니다." |
| **R08** | 타깃과 상관계수 $|r| \ge 0.95$ 또는 단일 범주로 완벽 분리되는 특성 | **🚨 데이터 누수(Leakage) 경고 (Critical)** → 해당 컬럼 `ignore` 추천 | "'판정코드' 변수가 타깃과 99.4% 일치합니다. 사후에 기록된 결과 변수(누수)일 가능성이 높으므로 학습 특성에서 제외할 것을 강력히 권장합니다." |
| **R09** | 고유값 비율 $> 95\%$인 숫자/문자열 컬럼 | 역할 `id` (학습 제외) 자동 지정 | "'바코드번호' 열은 행마다 값이 고유하여 일반화 패턴을 학습할 수 없습니다." |
| **R10** | 결측률 $> 60\%$ 컬럼 | 제외 또는 결측 여부 파생변수 안내 | "'보조센서3' 열의 78%가 비어 있습니다." |
| **R11** | 다중공선성 ($VIF > 10$ 또는 $|r| > 0.9$ 특성 쌍) | 선형모델 규제 강화, 변수 중요도 해석 시 그룹 단위로 해석 안내 | "'상부온도'와 '하부온도'의 상관계수가 0.96입니다. 순열 중요도가 둘로 나뉘어 작게 보일 수 있으니 주의하세요." |
| **R12** | 고차원 데이터 ($P / N > 0.2$, 특성 과다) | `feature_prune_kwargs={}` 활성화, `colsample_bytree` 축소 탐색 공간 제안 | "행 수 대비 특성 수가 많아 불필요한 노이즈 변수를 자동으로 가지치기(Feature Pruning)합니다." |
| **R13** | 고카디널리티 범주형 변수 (고유 범주 $> 100$개) | `CAT` (CatBoost) 가중 포함, 원핫 인코딩 계열 주의 | "품종 코드 범주가 240개입니다. 타깃 인코딩에 강한 CatBoost/LightGBM을 중심으로 구성합니다." |
| **R14** | 규격 한계 (LSL / USL) 입력됨 (회귀) | 학습 완료 후 **예측 공정능력(Cpk) 시뮬레이션** 자동 실행 | "규격(LSL=95, USL=105)이 입력되어 최적 공정 조건 도출 시 예상 Cpk와 불량률(PPM)을 함께 계산합니다." |
| **R15** | HPO(`num_trials > 1`) + Bagging 동시 활성화인데 `time_limit` 부족 | 시간 예산 증액 또는 HPO 비활성 + Stacking 우선 권장 (Linter 경고) | "5-fold Bagging과 HPO 20회 탐색을 동시에 켜면 최소 약 25분이 필요합니다. 현재 제한시간(3분)에서는 기본 하이퍼파라미터 + Bagging이 더 높은 성능을 냅니다." |

---

## 5. 통계 × ML 결합 검증 및 시각화·보고서 명세

기존 Open Minitab의 스타일과 완벽히 어우러지도록 모든 결과는 **통계적 신뢰구간·가설검정 표 + 대화형 Plotly 차트 + 원클릭 리포트 다운로드**로 제공한다.

1. **학습 전 통계 사전진단 리포트**:
   - 데이터 건강도 점수(100점 만점) + 조치 필요 항목 배지
   - 타깃 변수 분포 히스토그램 + 정규 확률도(Q-Q Plot) + I-MR 관리도(시간순 안정성)
   - 입력 인자별 영향력 사전 스크리닝 표:
     - 연속형 인자: Pearson $r$, Spearman $\rho$, p-value, FDR 보정 q-value
     - 범주형 인자: ANOVA F / Kruskal-Wallis H (회귀 타깃) 또는 $\chi^2$ / Cramér's V (분류 타깃)
     - 각 인자 옆에 `[기존 통계 페이지에서 정밀 분석 ↗]` 버튼 제공
2. **모델 평가 및 통계적 비교 검증**:
   - **리더보드**: 모델별 검증 점수, 테스트셋 점수, **Bootstrap 95% 신뢰구간**, 학습 시간, 1행당 추론 시간(ms), 파레토 차트(정확도 vs 추론 속도).
   - **회귀 진단 4분할도**: 기존 `/regression` 페이지와 동일한 Minitab 스타일 2×2 플롯 (실측 vs 예측 + 규격선, 잔차 vs 적합치, 잔차 정규확률도, 잔차 vs 관측순서).
   - **분류 진단 4분할도**: 혼동행렬(Confusion Matrix), ROC 곡선(AUC + CI), Precision-Recall 곡선, 임계값(Threshold) 변화에 따른 F1/정밀도/재현율 곡선.
   - **최고 앙상블 모델 vs 단일 경량 모델 동등성 검정 (TOST)**:
     - 무거운 스태킹 앙상블(예: `WeightedEnsemble_L2`)과 가장 빠른 단일 모델(예: `LightGBM_BAG_L1`)의 예측 오차 차이가 실무 허용 마진($\delta$) 이내로 **통계적으로 동등한지(TOST p-value < 0.05)** 자동 검정하여, 동등할 경우 *"단일 모델로 배포해도 성능 손실 없이 속도를 8배 높일 수 있습니다"*라고 추천!
3. **인자 영향도 해석 및 공정 최적화 (DOE 연동)**:
   - **순열 변수 중요도 (Permutation Importance)**: 중요도 막대 + 표준오차 + p-value 유의성 색상 표시.
   - **부분의존도 (1D PDP & 2D 교호작용 등고선도)**: 핵심 인자 변화에 따른 예측 반응 곡선과 두 인자 간 시너지 등고선도.
   - **What-if 시뮬레이터 & 최적 조건 역설계**:
     - 슬라이더를 움직여 공정 조건을 바꿀 때 예상 결과값과 불확실성 구간을 실시간 확인.
     - 목표(`최대화 / 최소화 / 목표값 맞춤`)를 지정하면 최적 공정 조건 후보 상위 5개를 탐색하고, 규격(LSL/USL) 대비 **예측 Cpk**를 산출.
     - **`[🧪 이 핵심 인자들로 확인 실험(DOE) 설계하러 가기]`** 버튼을 누르면 중요도 상위 2~4개 인자의 이름과 최적 탐색 범위가 `/doe` 페이지로 자동 전달됨!
4. **오프라인 보고서 출력**:
   - **`📥 단일 HTML 보고서 다운로드`**: Plotly 차트와 통계 표, 실험 설정, 한국어 요약 해설이 하나의 `.html` 파일로 묶여 사내 메일이나 보고서에 바로 첨부 가능 (외부 CDN 참조 0개).
   - **`📊 Excel 분석 결과표 다운로드 (.xlsx)`**: 리더보드, 변수 중요도, 테스트셋 예측값·잔차, 최적 조건 후보를 시트별로 정리한 엑셀 파일.
   - **`🧾 AI 연동용 요약 JSON / Markdown 다운로드`**: 외부 AI나 문서 작성에 바로 붙여넣을 수 있는 구조화 요약본.

---

## 6. 단계별 구현 로드맵 (Phase 1 ~ Phase 6)

구현 AI는 아래 6개 Phase를 순서대로 진행하며, 각 Phase가 끝날 때마다 완료 기준(DoD)을 자체 테스트로 검증한다.

### Phase 1: `omt_stats` 공통 통계 모듈 & 설정 기반 구축
- `config/policy.json`, `config/llm_config.json` 생성.
- `omt_stats/` 아래에 정규성, 이상점(Grubbs), 상관/FDR/VIF, 그룹검정(t/ANOVA/Kruskal/χ²), 동등성(TOST), 공정능력(Cpk), 관리도(I-MR), Bootstrap CI 함수 구현.
- `sample_data/automl_samples.py` 작성 (반도체 박막 두께 회귀 데이터 3,000행, 사출 성형 불량 분류 데이터 5,000행 — 의도적 누수 컬럼, Lot 그룹, 시간 드리프트, 이상점 포함).
- **DoD**: `python -c "import omt_stats"` 및 샘플 데이터 생성·기본 통계 검정 단위 테스트 통과.

### Phase 2: 디바이스 매니저(GPU/CPU 폴백) + 데이터 프로파일러 + 통계 사전진단 + 튜닝 Advisor
- `omt_automl/schemas.py`, `device_manager.py`, `data_store.py`, `profiler.py`, `stat_diagnosis.py` 구현.
- `omt_automl/advisor/` (`pre_rules.py`, `post_rules.py`, `linter.py`, `search_spaces.py`) 구현.
- **DoD**:
  - `device_manager.detect_device_status()`가 현재 환경의 GPU/CPU 상태를 정확히 반환하고, 강제로 GPU 실패를 모사했을 때 CPU로 폴백됨을 확인.
  - 샘플 데이터를 넣었을 때 누수 컬럼 경고(R08), 그룹 분할 추천(R06), 불균형 지표 추천(R03)이 정확히 생성됨.

### Phase 3: 멀티유저 SQLite 레지스트리 + 격리된 학습 워커 + AutoGluon 파이프라인
- `omt_automl/registry.py` (SQLite WAL, 실험 CRUD, FIFO 큐 스레드).
- `omt_automl/training/splitter.py`, `config_builder.py`, `worker.py` 구현.
- `omt_automl/evaluation/evaluator.py`, `explainer.py`, `plots.py` 구현.
- **DoD**: CLI 또는 파이썬 스크립트로 분류·회귀 샘플 학습 Job을 제출했을 때 서브프로세스에서 학습이 완료되고 `status.json`, 리더보드, 변수 중요도, 비교 통계 검정, Plotly 차트 JSON이 생성됨.

### Phase 4: 공정 최적화(What-if / 역설계 / 예측 Cpk) + 오프라인 보고서 + 플러그형 LLM 어댑터 + FastAPI 라우터
- `omt_automl/optimization/whatif.py`, `optimizer.py` 구현.
- `omt_automl/reporting/narrator.py`, `report_builder.py` (HTML, MD, JSON, XLSX) 구현.
- `omt_automl/llm/` (`base.py`, `gemini_provider.py`, `internal_provider.py`, `prompts.py`) 및 `fastapi_router.py` 구현.
- **DoD**:
  - LLM `mode="off"` 상태에서 완전한 한국어 요약과 오프라인 HTML/Excel 리포트가 생성됨.
  - `GEMINI_API_KEY`가 주어졌을 때 Gemini REST 호출이 정상 동작하고, 잘못된 키일 때도 에러 없이 기본 규칙 요약으로 폴백됨.

### Phase 5: Dash UI 페이지 3종 통합 및 FastAPI + Uvicorn 멀티유저 서버 연동
- `assets/automl.css` 작성 (라이트/다크 모드 지원).
- `pages/20_AutoML_Workflow.py` (`/automl`), `pages/21_AutoML_Experiments.py` (`/automl/experiments`), `pages/22_AutoML_Predict_Optimize.py` (`/automl/predict`) 구현.
- `app.py`를 **FastAPI + `WSGIMiddleware`(Dash 마운트) + `uvicorn.run(host="0.0.0.0")`** 구조로 업그레이드하고, `NAV_GROUPS`에 `("머신러닝 (AutoML)", ...)` 추가.
- `pages/0_Tool_Selector.py`에 AutoML 도구 카드와 결정 트리 경로 추가.
- 최적 인자를 `/doe` 페이지로 넘기는 세션 Store(`app-handoff-store`) 연동.
- **DoD**: `python app.py` 실행 후 웹 브라우저에서 샘플 데이터 원클릭 로드 → 사전진단 → 튜닝 추천 적용 → GPU/CPU 선택 → 학습 모니터링 → 결과 차트/보고서 다운로드 → What-if 및 DOE 연동까지 에러 없이 동작.

### Phase 6: 폐쇄망 배포 스크립트 및 전체 검증
- `offline/download_wheels.ps1` (외부망에서 wheel 수집), `offline/verify_system.py` (폐쇄망 반입 후 전체 기능 자가진단 스크립트) 작성.
- `README.md`에 AutoML 기능 안내, 멀티유저 서버 실행법, Gemini/사내 LLM 설정법 문서화.
- **DoD**: `verify_system.py` 실행 시 모든 모듈 import, 디바이스 폴백, 분류/회귀 학습, 리포트 생성, REST API 응답이 전 항목 PASS.

---

## 7. 구현 AI 준수 규칙
1. **모든 주석, docstring, 화면 텍스트, 에러 메시지는 100% 한국어**로 작성한다.
2. 시각화는 **오직 Plotly(`plotly.graph_objects`)만** 사용한다 (seaborn 사용 금지).
3. **다크 모드 가독성 필수 보장**: 신규 UI 컴포넌트에는 인라인 색상(`#fff`, `#333` 등) 하드코딩을 피하고 CSS 변수(`var(--app-surface)`, `var(--app-text)` 등)와 클래스 스타일을 사용하며, Plotly 차트는 `apply_chart_theme(fig, theme)`를 통해 라이트/다크 모드 모두에서 모든 글자와 축이 선명하게 보이도록 구현한다.
4. 외부 CDN에 의존하지 않고 사내 폐쇄망에서 화면과 다운로드 리포트가 깨지지 않도록 작성한다.
5. `autogluon` 패키지가 아직 설치되지 않은 PC에서도 `python app.py`가 죽지 않고 기존 16개 통계 페이지가 정상 작동하며, AutoML 페이지에서는 친절한 설치 안내 배너를 보여주도록 **지연 임포트(Lazy Import)**로 감싼다.
