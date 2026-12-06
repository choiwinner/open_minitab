# 📊 Open Minitab × AutoML — 사내 폐쇄망 호환 통계·품질 및 자동 머신러닝 통합 워크스페이스

**Open Minitab**은 제조·품질·엔지니어링 실무에서 사용하는 Minitab의 핵심 통계 검정 기능(정규성, t-검정, ANOVA, TOST 동등성, 공정능력 Cpk, SPC 관리도, Gage R&R, 상관·회귀, 플로우차트형 실험계획법 DOE)과 **AutoGluon 호환 멀티모델 AutoML(분류·회귀 스태킹 앙상블, 하이퍼파라미터 튜닝 Advisor, 공정 조건 역설계, 한국어 보고서 및 플러그형 AI 어시스턴트)**을 하나의 엔지니어링 루프로 통합한 웹 애플리케이션입니다.

---

## ✨ 핵심 통합 기능 (v2.0 신규 업그레이드)

1. **🤖 Minitab × AutoML 하이브리드 워크플로우 (`/automl`)**:
   - **사전 통계 진단**: 데이터 건강도 점수, 타깃 정규성(Shapiro-Wilk/AD), Grubbs 이상점, I-MR 공정 드리프트, 다중공선성(VIF), 변수별 유의성(BH-FDR 보정 q-value), **데이터 누수(Target Leakage) 자동 탐지**.
   - **지능형 하이퍼파라미터 튜닝 Advisor**: 데이터 특성(불균형, 그룹/Lot 구조, 시계열 드리프트, 이상점, 데이터 규모 티어)에 맞춰 최적 평가지표·분할 방식·배깅/스태킹·탐색 공간을 추천하고 **원클릭 자동 적용** 및 **실시간 Linter(예상 학습 시간/메모리 추산)** 제공.
   - **상업용 라이선스 100% 안전 보장**: 비상업 제한 모델을 원천 차단하고, Apache-2.0 / BSD / MIT 라이선스 모델(`GBM`, `CAT`, `XGB`, `RF`, `XT`, `LR`, `NN_TORCH`, `FASTAI`, `KNN` + `WeightedEnsemble_L2` 스태킹)만 사용.
   - **Minitab 통계 사후 검증**: 최고 앙상블 모델과 고속 단일 모델 간 **TOST 동등성 검정** 및 쌍체 t/Wilcoxon 비교를 통해 설비 배포 최적 모델 추천, 순열 변수 중요도(p-value 유의성 검증), 1D PDP 및 2D 교호작용 등고선 제공.
2. **⚡ CPU 기본 + NVIDIA GPU(CUDA) 자동 인식 및 CPU 안전 폴백**:
   - 서버의 CUDA GPU 가용성과 여유 VRAM을 자동 진단하며, 사용자가 `자동` / `GPU 강제` / `CPU 고정`을 선택할 수 있습니다.
   - 사용자가 GPU를 선택했더라도 CUDA 미설치·DLL 초기화 오류·VRAM 부족 발생 시 **절대 중단되지 않고 즉시 CPU 멀티코어 모드로 자동 전환(Fallback)**하여 학습을 완주합니다.
3. **🎯 실시간 What-If 시뮬레이터 · 최적 공정 역설계 · DOE 원클릭 연동 (`/automl/predict`)**:
   - 공정 인자 슬라이더/입력값 조정에 따른 실시간 예측치 + 95% 앙상블 예측구간 + 외삽(학습 범위 이탈) 경고.
   - 목표값 수렴(Target) / 최대화(Max) / 불량률 최소화(Min)를 위한 **최적 공정 레시피 Top 5 역설계** 및 몬테카를로 시뮬레이션 기반 **예상 Cp / Cpk / PPM** 산출.
   - 도출된 핵심 상위 인자와 최적 수준(Low/Center/High)을 **실험계획법(DOE) 설계 마법사(`/doe-design`)로 원클릭 전달**하여 확인 실험표를 즉시 생성.
4. **🧪 초보자 친화형 실험계획법(DOE) — ① 설계 마법사(`/doe-design`) → ② 결과 분석(`/doe-analysis`)**: 객관식 8단계 질문으로 부분요인·완전요인·PB·CCD·Box-Behnken·라틴 하이퍼큐브 설계를 만들고 CSV·절차서를 내려받은 뒤, 실험 결과 CSV를 업로드해 분석합니다.
   - 현업 언어로 풀어쓴 1분 용어 사전 + 4단계 플로우차트 질문으로 **선별 부분요인($2^{k-p}$)**, **완전요인($2^k$)**, **반응표면법(RSM 중심합성설계 CCD)** 실험표를 자동 생성하고 2차 곡선($X^2$) 효과까지 분석.
5. **📑 단독 실행형 보고서 4종 & 플러그형 AI 어시스턴트**:
   - 외부 LLM 없이도 100% 동작하는 **내장 한국어 통계·ML 자동 해설기** 탑재.
   - **독립 실행형 HTML 보고서**(Plotly 차트 내장), **다중 시트 Excel(`.xlsx`) 보고서**, **Markdown 요약**, **설정 JSON** 원클릭 다운로드.
   - 평가용 **Google Gemini API** 및 추후 **사내 폐쇄망 LLM(vLLM/Ollama 등 OpenAI 호환 API)** 플러그형 연동 지원 (원본 데이터 행은 전송하지 않고 집계 통계량 `summary.json`만 전송하는 보안 가드 적용).
6. **☀️/🌙 완벽한 라이트 & 다크 모드 가독성**:
   - 전체 페이지와 모든 Plotly 차트가 라이트 모드와 다크 모드(`.theme-dark`) 전환 시 글자 겹침이나 안 보이는 텍스트 없이 선명한 대비로 동기화됩니다.

---

## 🛠️ 제공되는 전체 분석 도구 (총 18개 페이지 + REST API)

| 카테고리 | 분석 도구 | 경로 (`URL`) | 주요 분석 내용 및 제공 지표 |
| :--- | :--- | :--- | :--- |
| **시작하기** | **🧭 분석 도구 선택 가이드** | `/` | 질문 트리 가이드, 상황 키워드 검색, 전체 카탈로그 |
| **머신러닝 (AutoML)** | **🤖 AutoML 통합 분석** | `/automl` | 쉬운 8단계 마법사(데이터·EDA·목표·정리·학습·선택/튜닝·성능그래프·예측/DOE연계), HTML/Excel 보고서 |
| | **🗂️ 실험 이력 · 모델 비교** | `/automl/experiments` | 멀티유저 SQLite WAL 실험 레지스트리, 실험 A vs B 쌍체 검정 및 TOST 비교 |
| | **🎯 예측 · 공정 역설계** | `/automl/predict` | 실시간 What-If 시뮬레이터, 최적 공정 조건 역설계(예상 Cpk), 배치 예측, DOE 연동 |
| **관계 · 실험 최적화** | **🧪 DOE ① 실험 설계** | `/doe-design` | 객관식 질문형 설계 마법사(스크리닝/요인/RSM/공간충전), 해상도·교락·검출력 진단, CSV·절차서 출력 |
| | **📊 DOE ② 결과 분석** | `/doe-analysis` | 결과 CSV 업로드, 주효과·교호작용·2차항 분석, 반응 최적화 |
| | **📈 상관 · 회귀 분석** | `/regression` | Pearson $r$ / Spearman $\rho$, 1~3차 회귀식, $R^2_{\text{adj}}$, $R^2_{\text{pred}}$, 95% CI/PI, 잔차도 |
| **평균 차이 검정** | **🎯 1-Sample t 검정** | `/1-one-sample-t-test` | 단일 표본 t-검정, Shapiro-Wilk 정규성, Wilcoxon 부호순위(비모수), 검정력·표본 크기 |
| | **👬 2-Sample t 검정** | `/2-two-samples-t-test` | Welch / Pooled t-검정, F 등분산 검정, Mann-Whitney U(비모수) |
| | **🔄 Paired t 검정** | `/3-paired-samples-t-test` | 대응표본(전/후) 평균 차이 t-검정, 쌍체 Wilcoxon 부호순위(비모수) |
| | **📊 일원 분산분석 (ANOVA)** | `/anova` | Fisher / Welch ANOVA, Levene·Bartlett 등분산, Tukey HSD 사후검정, Kruskal-Wallis |
| **동등성 검정 (TOST)** | **🎯 1-Sample 동등성 검정** | `/1-4-one-sample-equivalence-test` | 목표값 대비 허용 오차 내 동등성(TOST) 입증, $(1-2\alpha)$ 신뢰구간 |
| | **🤝 2-Sample 동등성 검정** | `/2-2-two-samples-equivalence-test` | 두 그룹 평균 차이의 동등성(TOST) 입증, 비심 t-분포 검정력 곡선 |
| **분포 · 산포 · 비율** | **📐 분산(산포) 비교 검정** | `/variance-test` | 2~4그룹 산포 비교, F-검정, Bartlett 검정, Levene 검정 |
| | **🧮 불량률(비율)·카이제곱** | `/proportion-test` | 1-비율/2-비율 검정, Fisher 정확 검정, 카이제곱($\chi^2$), 오즈비 |
| | **〰️ 2-Sample KS 검정** | `/4-two-samples-ks-test` | 경험적 누적분포함수(ECDF) 비교, Kolmogorov-Smirnov $D$ 통계량 |
| | **🚨 이상점 검정 (Grubbs)** | `/1-3-outlier-test` | 반복적 Grubbs 이상점 탐지($G$, $G_{\text{crit}}$, P-Value) |
| **공정 · 측정 품질** | **📉 SPC 관리도** | `/spc` | I-MR 관리도, $\bar{X}-R$ / $\bar{X}-S$ 관리도, Nelson Rules 이상점 탐지 |
| | **🏭 공정능력 분석 (Cpk)** | `/7-capability-analysis` | 단기($C_p, C_{pk}$) / 장기($P_p, P_{pk}$) / Taguchi $C_{pm}$, 기대·관측 PPM |
| | **📏 측정 시스템 (Gage R&R)** | `/msa` | 교차(Crossed) 2원 ANOVA, 반복성·재현성 `%Study Var`, `%Tolerance`, `ndc` |

---

## 💻 설치 및 사내 폐쇄망 반입 방법

본 프로젝트는 **외부 CDN 의존성 0건(100% 완전 오프라인)**으로 구성되어 있습니다. Bootstrap 5.3.1 CSS(`assets/00_bootstrap.min.css`), FastAPI Swagger UI(`offline/static/swagger-ui/`), Dash/Plotly 런타임 번들이 모두 로컬에서 서빙되며, 나머지 모든 통계·AutoML·튜닝 Advisor·보고서 엔진도 순수 Python 폴더(`omt_stats/`, `omt_automl/`, `pages/`, `config/`)로 구현되어 있어 **외부 인터넷 없이 폐쇄망에서 단독 실행**할 수 있습니다.

### 1. 일반 환경 (`uv` 권장) 설치
```powershell
cd c:\python\open_minitab
uv venv .venv
uv pip install -r requirements.txt
```

### 2. 사내 폐쇄망(Air-Gapped) 반입 및 오프라인 설치

> ⚠️ **Python 버전 일치 주의**: 외부 PC에서 Wheel을 수집할 때와 폐쇄망 PC에 설치할 때의 **Python 주/부 버전(예: 3.12)**이 같아야 바이너리 패키지(`numpy`, `scipy`, `lightgbm`, `xgboost`, `catboost` 등)가 정상 설치됩니다.

#### Step 1) 외부 인터넷 PC에서 오프라인 패키지(`wheelhouse/`) 수집
```powershell
cd c:\python\open_minitab

# 기본 실행: 프로젝트 .venv의 Python 버전을 자동 감지하여 호환 Wheel 수집
powershell -ExecutionPolicy Bypass -File offline\download_wheels.ps1

# (선택) 폐쇄망 PC의 Python 버전을 직접 지정해야 하는 경우 (예: 3.12)
powershell -ExecutionPolicy Bypass -File offline\download_wheels.ps1 -PythonVersion 3.12

# (선택) AutoGluon Tabular 풀 엔진까지 함께 수집하는 경우
powershell -ExecutionPolicy Bypass -File offline\download_wheels.ps1 -IncludeAutoGluon
```
- 스크립트 실행 시 로컬 오프라인 정적 자산 3종(`assets/00_bootstrap.min.css`, `offline/static/swagger-ui/swagger-ui.css`, `swagger-ui-bundle.js`) 존재 여부를 자동 검증한 뒤 `wheelhouse/` 폴더에 `.whl` 파일을 저장합니다.
- `wheelhouse/` 폴더는 대용량 패키지 캐시이므로 `.gitignore`에 제외되어 Git에 커밋되지 않습니다.

#### Step 2) 폐쇄망 PC로 프로젝트 복사 및 오프라인 설치
1. 프로젝트 폴더 전체(`wheelhouse/` 포함, `.venv/`는 제외 권장)를 압축하여 폐쇄망 PC로 복사합니다.
2. 폐쇄망 PC에서 가상환경을 생성하고 인터넷 연결 없이 오프라인 설치합니다.
   - **`uv`가 설치된 경우 (권장)**:
     ```powershell
     cd c:\python\open_minitab
     uv venv .venv --no-python-downloads
     uv pip install --no-index --find-links ./wheelhouse -r requirements.txt
     ```
   - **`uv` 없이 표준 Python만 설치된 경우**:
     ```powershell
     cd c:\python\open_minitab
     python -m venv .venv
     .venv\Scripts\pip.exe install --no-index --find-links=./wheelhouse -r requirements.txt
     ```

#### Step 3) 폐쇄망 설치 및 CDN 제로(오프라인) 무결성 검증
```powershell
.venv\Scripts\python.exe -X utf8 offline/verify_system.py
```
- **전체 8단계 검증**이 자동 실행되며, 8단계에서 Dash(`/`)·FastAPI(`/docs`)·독립 HTML 보고서의 외부 CDN 참조 0건과 로컬 Bootstrap/Swagger UI 서빙을 최종 확인합니다.

---

## 🚀 실행 방법 (단일 PC & 사내 멀티유저 서버)

### 1. 웹 애플리케이션 실행
```powershell
# 내 PC 전용 실행 (기본값: 127.0.0.1)
.venv\Scripts\python.exe app.py

# 사내망 동료 PC와 함께 접속할 때 (0.0.0.0 바인딩 · 사내 IP 자동 표시)
$env:OMT_HOST='0.0.0.0'; .venv\Scripts\python.exe app.py
```
- `fastapi`와 `uvicorn`이 설치된 경우 자동으로 **FastAPI + Uvicorn 멀티유저 서버**로 기동되며, 미설치 환경에서는 **멀티스레드 Dash/Flask 서버(`threaded=True`)**로 즉시 기동됩니다.
- 브라우저에서 **`http://127.0.0.1:8050`** (또는 사내망 IP `http://<서버IP>:8050`)으로 접속하며, REST API 문서 **`http://127.0.0.1:8050/docs`**도 외부 CDN 없이 로컬 Swagger UI로 동작합니다.

### 2. 단독 CLI 모드 실행 (웹 브라우저 없이 배치 학습)
```powershell
.venv\Scripts\python.exe -X utf8 -m omt_automl --sample semi_thickness_reg --device auto
```

### 3. 전체 시스템 무결성 자동 검증 실행 (8단계 · CDN 제로 포함)
```powershell
.venv\Scripts\python.exe -X utf8 offline/verify_system.py
```

---

## 🤖 Gemini API 및 사내 LLM 설정 방법 (`config/llm_config.json`)

- **LLM 없이 단독 사용 (`mode: "off"`)**: 기본값으로 내장 한국어 통계·ML 해설 엔진이 100% 오프라인으로 동작합니다.
- **Google Gemini API 평가 (`mode: "gemini"`)**: 웹 화면 `/automl`의 **8단계 [🤖 AI 엔지니어링 자문]** 영역에서 Gemini API Key를 입력하거나, 환경변수 `GEMINI_API_KEY`를 설정하면 즉시 Gemini 심층 분석이 활성화됩니다.
- **사내 폐쇄망 LLM 연동 (`mode: "internal"`)**: `config/llm_config.json`의 `internal.base_url`에 사내 vLLM / Ollama 서버 주소(`http://사내서버:8000/v1/chat/completions`)를 입력하면 코드 수정 없이 사내 AI와 연동됩니다.
