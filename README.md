# 📊 Open Minitab — 웹 기반 통계·품질 분석 워크스페이스

**Open Minitab**은 제조·품질·엔지니어링 실무에서 자주 사용하는 Minitab의 핵심 통계 분석 기능을 웹 브라우저에서 간편하게 수행할 수 있도록 제작한 **Python Dash 기반 통계 분석 애플리케이션**입니다.

엑셀(Excel)이나 메모장에서 데이터 열을 복사해 붙여넣기만 하면 **정규성 검정, 모수·비모수 가설 검정, 동등성 검정(TOST), 공정능력(Cpk), SPC 관리도, 측정시스템 분석(Gage R&R), 상관·회귀, 실험계획법(DOE)** 결과와 대화형 그래프를 즉시 확인하고, 단일 HTML 리포트 파일로 저장할 수 있습니다.

---

## ✨ 주요 특징

- **🧭 맞춤형 분석 도구 선택 가이드**: 통계 기법 이름이 헷갈릴 때 *질문 단계별 선택(결정 트리)* 또는 *자연어 상황 검색*으로 알맞은 분석 도구를 추천받을 수 있습니다.
- **☀️/🌙 라이트 & 다크 모드 지원**: 좌측 사이드바 상단에서 눈이 편안한 화면 테마를 즉시 전환할 수 있으며, 브라우저에 설정이 자동 저장됩니다.
- **📋 원클릭 샘플 데이터 탑재**: 모든 분석 페이지에 **샘플 데이터 불러오기** 버튼이 제공되어 별도 데이터 없이도 즉시 기능을 테스트해 볼 수 있습니다.
- **🔄 모수 + 비모수 검정 및 검정력(Power) 동시 제공**: 데이터가 정규분포를 따르지 않을 때도 분석이 중단되지 않으며, **Wilcoxon 부호순위 검정, Mann-Whitney U 검정, Kruskal-Wallis 검정** 등 비모수 대안 결과와 **필요 표본 크기(Sample Size)**를 함께 안내합니다.
- **📥 독립 실행형 HTML 리포트 다운로드**: 분석 결과 표와 대화형 Plotly 차트가 하나로 묶인 `.html` 리포트 파일을 다운로드하여 오프라인에서도 열람·공유할 수 있습니다.

---

## 🛠️ 제공되는 통계 분석 도구 (총 15종 + 선택 가이드)

| 카테고리 | 분석 도구 | 경로 (`URL`) | 주요 분석 내용 및 제공 지표 |
| :--- | :--- | :--- | :--- |
| **시작하기** | **🧭 분석 도구 선택 가이드** | `/` | 질문 트리 가이드, 상황 키워드 검색, 전체 카탈로그 |
| **평균 차이 검정** | **🎯 1-Sample t 검정** | `/1-one-sample-t-test` | 단일 표본 t-검정, Shapiro-Wilk 정규성, Wilcoxon 부호순위(비모수), 검정력·표본 크기 |
| | **👬 2-Sample t 검정** | `/2-two-samples-t-test` | Welch / Pooled t-검정, F 등분산 검정, Mann-Whitney U(비모수), 실무형/전통형 리포트 |
| | **🔄 Paired t 검정** | `/3-paired-samples-t-test` | 대응표본(전/후) 평균 차이 t-검정, 쌍체 Wilcoxon 부호순위(비모수), 검정력·표본 크기 |
| | **📊 일원 분산분석 (ANOVA)** | `/anova` | Fisher / Welch ANOVA, Levene·Bartlett 등분산, Tukey HSD 사후검정(그룹 문자), Kruskal-Wallis |
| **동등성 검정 (TOST)** | **🎯 1-Sample 동등성 검정** | `/1-4-one-sample-equivalence-test` | 목표값 대비 허용 오차 내 동등성(TOST) 입증, $(1-2\alpha)$ 신뢰구간, 표본 크기 시뮬레이터 |
| | **🤝 2-Sample 동등성 검정** | `/2-2-two-samples-equivalence-test` | 두 그룹 평균 차이의 동등성(TOST) 입증, 비심 t-분포 기반 검정력 곡선 및 필요 샘플 수 |
| **분포 · 산포 · 비율** | **📐 분산(산포) 비교 검정** | `/variance-test` | 2~4그룹 산포 비교, 표준편차 신뢰구간, F-검정(비율 CI), Bartlett 검정, Levene(중앙값) 검정 |
| | **🧮 불량률(비율)·카이제곱** | `/proportion-test` | 1-비율(정확 이항·Clopper-Pearson CI), 2-비율 Z-검정, Fisher 정확 검정, 카이제곱($\chi^2$), 오즈비 |
| | **〰️ 2-Sample KS 검정** | `/4-two-samples-ks-test` | 경험적 누적분포함수(ECDF) 비교, Kolmogorov-Smirnov $D$ 통계량 및 위치 보정 비교 |
| | **🚨 이상점 검정 (Grubbs)** | `/1-3-outlier-test` | 반복적 Grubbs 이상점 탐지($G$, $G_{\text{crit}}$, P-Value), 임계선 박스 플롯, 정규 확률도 |
| **공정 · 측정 품질** | **📉 SPC 관리도** | `/spc` | I-MR 관리도($m=1$), $\bar{X}-R$ / $\bar{X}-S$ 관리도($m\ge 2$), Nelson Rules(1~4) 이상점 자동 탐지 |
| | **🏭 공정능력 분석 (Cpk)** | `/7-capability-analysis` | 단기($C_p, C_{pk}$, 합동 SD $c_4$ 보정) / 장기($P_p, P_{pk}$) / Taguchi $C_{pm}$, 기대·관측 PPM |
| | **📏 측정 시스템 (Gage R&R)** | `/msa` | 교차(Crossed) 2원 ANOVA, 교호작용 자동 풀링, 반복성·재현성 `%Study Var`, `%Tolerance`, `ndc` |
| **관계 · 실험 최적화** | **📈 상관 · 회귀 분석** | `/regression` | Pearson $r$ / Spearman $\rho$, 1~3차 회귀식, $R^2_{\text{adj}}$, PRESS 기반 $R^2_{\text{pred}}$, 95% CI/PI 대역, 잔차 4분할도 |
| | **🧪 실험 계획법 (DOE)** | `/doe` | 2수준 완전요인설계($2^2 \sim 2^4$) 생성, 주효과·교호작용 효과도, 효과 파레토 차트, 반응 최적화기 |

---

## 💻 설치 방법 (Installation)

본 프로젝트는 **Python 3.10 이상** 환경을 권장하며, 빠른 가상환경 관리를 위해 [`uv`](https://docs.astral.sh/uv/)를 기본으로 사용합니다.

### 방법 1. `uv`를 사용한 설치 (권장)

1. 프로젝트 폴더로 이동합니다.
   ```powershell
   cd c:\python\open_minitab
   ```

2. `.venv` 가상환경을 생성합니다.
   ```powershell
   uv venv .venv
   ```

3. 필요한 패키지를 설치합니다.
   ```powershell
   uv pip install -r requirements.txt
   ```

### 방법 2. 기본 Python `venv` + `pip`를 사용한 설치

`uv`가 설치되어 있지 않은 경우 표준 Python 내장 모듈로 동일하게 설치할 수 있습니다.

```powershell
cd c:\python\open_minitab
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🚀 실행 방법 (How to Run)

1. 터미널(PowerShell 또는 명령 프롬프트)에서 아래 명령어로 서버를 실행합니다.

   ```powershell
   # uv 가상환경 Python으로 직접 실행
   .venv\Scripts\python.exe app.py
   ```
   *(또는 `uv run python app.py` 명령어로도 실행할 수 있습니다.)*

2. 서버가 시작되면 터미널에 아래와 같이 접속 주소가 출력됩니다.
   ```text
   ==================================================
   서버가 시작되었습니다! 아래 주소로 접속하세요:
   - 로컬 접속 (내 컴퓨터): http://127.0.0.1:8050
   - 네트워크 접속 (타 PC 공유): http://<내_IP_주소>:8050
   ==================================================
   ```

3. 웹 브라우저(Chrome, Edge 등)를 열고 **`http://127.0.0.1:8050`** 에 접속합니다.
   - 같은 사내망/동일 네트워크에 있는 동료 PC에서도 `http://<내_IP_주소>:8050` 주소로 접속하여 함께 사용할 수 있습니다.

---

## 📁 프로젝트 구조 (Directory Structure)

```text
open_minitab/
├── app.py                                   # 메인 Dash 애플리케이션 엔트리포인트 (사이드바·테마 관리)
├── requirements.txt                         # 필수 Python 패키지 목록
├── README.md                                # 프로젝트 소개, 설치 및 실행 가이드
├── assets/
│   ├── 01_config.js                         # 클라이언트 사이드 스크립트 설정
│   ├── theme.css                            # 전체 레이아웃 및 라이트/다크 모드 스타일시트
│   └── tool_selector.css                    # 분석 도구 선택 가이드 전용 스타일시트
└── pages/
    ├── 0_Tool_Selector.py                   # [홈] 분석 도구 선택 가이드 (결정 트리 / 키워드 검색)
    ├── 1_One_sample_t-test.py               # 1-Sample t 검정 & Wilcoxon 부호순위 검정
    ├── 1_3_Outlier_test.py                  # 이상점 검정 (반복적 Grubbs' Test)
    ├── 1_4_One_sample_equivalence_test.py   # 1-Sample 동등성 검정 (TOST) & 표본 크기 계산
    ├── 2_Two_samples_t-test.py              # 2-Sample t 검정 & Mann-Whitney U 검정
    ├── 2_2_Two_samples_equivalence_test.py  # 2-Sample 동등성 검정 (TOST) & 표본 크기 계산
    ├── 3_Paired_samples_t-test.py           # Paired t 검정 & 쌍체 Wilcoxon 검정
    ├── 4_Two_samples_ks-test.py             # 2-Sample Kolmogorov-Smirnov 분포 검정
    ├── 5_One_way_ANOVA.py                   # 일원 분산분석 (ANOVA / Welch / Tukey HSD / Kruskal-Wallis)
    ├── 7_Capability_Analysis.py             # 공정능력 분석 (Cp, Cpk, Pp, Ppk, Cpm, PPM)
    ├── 8_MSA_Gage_RnR.py                    # 측정 시스템 분석 (Crossed Gage R&R ANOVA)
    ├── 9_Correlation_Regression.py          # 상관 및 회귀 분석 (1~3차 다항 회귀, CI/PI, 잔차도)
    ├── 10_DOE_Analysis.py                   # 실험 계획법 (2수준 완전요인설계 & 반응 최적화)
    ├── 11_SPC_Control_Chart.py              # SPC 관리도 (I-MR / Xbar-R / Xbar-S & Nelson Rules)
    ├── 12_Variance_Test.py                  # 분산(산포) 비교 검정 (F / Bartlett / Levene)
    └── 13_Proportion_ChiSquare.py           # 불량률(모비율) 및 카이제곱·Fisher 정확 검정
```
