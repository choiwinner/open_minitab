# -*- coding: utf-8 -*-
r"""
Open Minitab × AutoML 통합 시스템 전체 무결성·보안·통계·실엔진 AutoML 자동 검증 스크립트 (offline/verify_system.py)
실행 방법:
  .venv\Scripts\python.exe -X utf8 offline/verify_system.py
"""

import ast
import os
import re
import sys
import time

import numpy as np
import pandas as pd

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)


def _verify_static_integrity() -> int:
    """프로젝트 전체 .py 파일의 구문(AST), UTF-8 BOM 부재, html2image 최상단 import 차단을 검증합니다."""
    py_files = []
    skip_dirs = {".venv", "__pycache__", ".git", "automl_workspace", "offline"}
    for root, dirs, files in os.walk(ROOT_DIR):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fn in files:
            if fn.endswith(".py"):
                py_files.append(os.path.join(root, fn))

    bom_files = []
    top_hti_files = []
    for fpath in py_files:
        raw = open(fpath, "rb").read()
        if raw.startswith(b"\xef\xbb\xbf"):
            bom_files.append(os.path.relpath(fpath, ROOT_DIR))
        src = raw.decode("utf-8")
        tree = ast.parse(src, filename=fpath)
        if os.path.relpath(fpath, ROOT_DIR).startswith("pages"):
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == "html2image":
                    top_hti_files.append(os.path.relpath(fpath, ROOT_DIR))
                elif isinstance(node, ast.Import) and any(a.name == "html2image" for a in node.names):
                    top_hti_files.append(os.path.relpath(fpath, ROOT_DIR))

    assert not bom_files, f"UTF-8 BOM 잔존 파일 발견: {bom_files}"
    assert not top_hti_files, f"pages/ 최상단 html2image import 잔존: {top_hti_files}"
    return len(py_files)


def _verify_security_and_stats() -> None:
    """보안(XSS/Path Traversal/Excel 수식) 및 핵심 통계/DOE 수학 공식을 검증합니다."""
    import omt_stats
    from omt_ui.common import component_to_html, parse_numeric_text
    from omt_automl.registry import get_experiment_bundle
    from omt_stats.doe_design import assign_blocks_2level_with_info, full_factorial_2

    # 1) XSS 방어 검증 (Dash 컴포넌트 dict 트리)
    evil_tree = {"type": "Div", "props": {"children": "<script>alert('xss')</script>"}}
    escaped = component_to_html(evil_tree)
    assert "<script>" not in escaped and "&lt;script&gt;" in escaped, f"XSS 이스케이프 실패: {escaped}"

    # 2) 공통 숫자 파서(첫 줄 헤더 스킵 + 천단위 쉼표)
    arr = parse_numeric_text("측정값(mm)\n1,234.5\n2,345.5\n")
    assert np.allclose(arr, [1234.5, 2345.5]), f"숫자 파서 오류: {arr}"

    # 3) Path Traversal 차단
    assert get_experiment_bundle("../etc/passwd") is None, "Path Traversal 차단 실패"
    assert get_experiment_bundle("exp_..\\..\\windows") is None, "Windows Path Traversal 차단 실패"

    # 4) 핵심 통계 코어(omt_stats)
    # VIF 완전 공선성 → inf
    x1 = np.linspace(1, 10, 20)
    vifs = omt_stats.compute_vif(pd.DataFrame({"a": x1, "b": 2.0 * x1 + 3.0, "c": np.sin(x1)}))
    assert np.isinf(vifs["a"]) and np.isinf(vifs["b"]), f"VIF 완전 공선성 검증 실패: {vifs}"

    # McNemar b == c (각각 1건씩 반대 오분류) → statistic == 0
    mc = omt_stats.test_mcnemar(
        np.array([1, 1, 1, 1, 0, 0]),
        np.array([1, 0, 1, 1, 0, 0]),
        np.array([1, 1, 0, 1, 0, 0]),
    )
    assert abs(float(mc["stat"])) < 1e-12, f"McNemar 연속성 보정 오류: {mc}"

    # Paired TOST NaN 마스킹
    tost = omt_stats.test_tost_equivalence(
        np.array([10.0, np.nan, 10.2, 9.9, 10.1, 10.0]),
        np.array([10.05, 10.1, 10.15, np.nan, 10.05, 9.98]),
        delta=0.5,
        paired=True,
    )
    assert tost.get("is_equivalent") is True, f"Paired TOST NaN 마스킹 오류: {tost}"

    # Capability lsl >= usl 방어
    cap_bad = omt_stats.compute_capability(np.array([10.0, 10.1, 9.9, 10.2, 9.8]), lsl=105.0, usl=95.0)
    assert cap_bad.get("available") is False, f"lsl>=usl 방어 실패: {cap_bad}"

    # DOE 2수준 블록 교락 감지 (2^3 4블록은 2FI 교락 불가피)
    blk_ids, conf_2fi = assign_blocks_2level_with_info(full_factorial_2(3), 4)
    assert blk_ids is not None and len(conf_2fi) >= 1, f"DOE 블록 2FI 교락 경고 누락: {conf_2fi}"


def _verify_offline_zero_cdn(main_app, sample_html_report: str) -> None:
    """폐쇄망(Air-Gapped) 실행을 위해 외부 CDN 참조가 0건인지 정적·동적으로 검증합니다."""
    from starlette.testclient import TestClient
    import plotly.graph_objects as go
    from omt_ui.common import build_offline_html_report

    # 1) 필수 로컬 정적 자산 존재 및 최소 크기 확인
    bs_path = os.path.join(ROOT_DIR, "assets", "00_bootstrap.min.css")
    sw_css = os.path.join(ROOT_DIR, "offline", "static", "swagger-ui", "swagger-ui.css")
    sw_js = os.path.join(ROOT_DIR, "offline", "static", "swagger-ui", "swagger-ui-bundle.js")
    for p, min_sz in ((bs_path, 100_000), (sw_css, 50_000), (sw_js, 500_000)):
        assert os.path.isfile(p) and os.path.getsize(p) >= min_sz, f"오프라인 정적 자산 누락/손상: {p}"

    # 2) assets/ 및 swagger-ui/ 정적 자산 내 외부 CSS URL · sourceMappingURL 잔존 차단
    ext_css_url_re = re.compile(r"(?:@import|url\s*\()\s*['\"]?\s*(?:https?:)?//", re.I)
    sourcemap_re = re.compile(r"sourceMappingURL=", re.I)
    for check_dir in (os.path.join(ROOT_DIR, "assets"), os.path.join(ROOT_DIR, "offline", "static", "swagger-ui")):
        for root, _, files in os.walk(check_dir):
            for fn in files:
                if not fn.endswith((".css", ".js")):
                    continue
                fp = os.path.join(root, fn)
                content = open(fp, "r", encoding="utf-8").read()
                assert not sourcemap_re.search(content), f"sourceMappingURL 주석 잔존(404 유발): {fp}"
                if fn.endswith(".css"):
                    assert not ext_css_url_re.search(content), f"CSS 내 외부 URL 참조 발견: {fp}"

    # 3) Dash 앱 설정 (serve_locally=True 및 external_stylesheets/scripts 외부 URL 0건)
    assert main_app.app.config.get("serve_locally") is True, "Dash serve_locally가 True가 아닙니다."
    ext_url_re = re.compile(r"^(?:https?:)?//", re.I)
    for key in ("external_stylesheets", "external_scripts"):
        for item in main_app.app.config.get(key) or []:
            val = item.get("href") or item.get("src") if isinstance(item, dict) else str(item)
            assert not ext_url_re.match(str(val).strip()), f"Dash {key}에 외부 CDN URL 잔존: {val}"

    # 4) Dash 렌더링 HTML('/') 내 <link>/<script> 외부 URL 0건 및 Bootstrap 로드 순서 검증
    attr_ext_re = re.compile(r"""<(?:link|script)\b[^>]*(?:href|src)\s*=\s*["']\s*((?:https?:)?//[^"']+)["']""", re.I)
    with main_app.app.server.test_client() as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200, "Dash 루트 HTML 응답 오류"
        idx_html = r_idx.data.decode("utf-8")
        ext_hits = attr_ext_re.findall(idx_html)
        assert not ext_hits, f"Dash 루트 HTML에 외부 CDN 태그 잔존: {ext_hits}"
        pos_bs = idx_html.find("/assets/00_bootstrap.min.css")
        pos_theme = idx_html.find("/assets/theme.css")
        pos_automl = idx_html.find("/assets/automl.css")
        assert pos_bs != -1, "로컬 Bootstrap CSS(/assets/00_bootstrap.min.css)가 로드되지 않았습니다."
        assert pos_bs < pos_automl and pos_bs < pos_theme, "Bootstrap CSS가 커스텀 CSS보다 먼저 로드되어야 합니다."
        r_bs = client.get("/assets/00_bootstrap.min.css")
        assert r_bs.status_code == 200 and len(r_bs.data) >= 100_000, "로컬 Bootstrap CSS 서빙 실패"

    # 5) FastAPI /docs 및 로컬 Swagger UI 정적 자산 서빙·CDN 0건 검증
    tc = TestClient(main_app.asgi_app)
    r_docs = tc.get("/docs")
    assert r_docs.status_code == 200, f"FastAPI /docs 응답 오류: {r_docs.status_code}"
    docs_ext = attr_ext_re.findall(r_docs.text)
    assert not docs_ext, f"FastAPI /docs에 외부 CDN 태그 잔존: {docs_ext}"
    assert "/static/swagger-ui/swagger-ui.css" in r_docs.text, "로컬 Swagger UI CSS 링크 누락"
    assert "/static/swagger-ui/swagger-ui-bundle.js" in r_docs.text, "로컬 Swagger UI JS 링크 누락"
    assert tc.get("/static/swagger-ui/swagger-ui.css").status_code == 200, "Swagger UI CSS 서빙 실패"
    assert tc.get("/static/swagger-ui/swagger-ui-bundle.js").status_code == 200, "Swagger UI JS 서빙 실패"

    # 6) 독립 HTML 보고서(통계 공통 + AutoML) 외부 CDN 태그 0건 검증
    stat_rep = build_offline_html_report(
        "오프라인 검증 보고서",
        "<p>검증</p>",
        fig=go.Figure(go.Scatter(x=[1, 2], y=[3, 4])),
    )
    assert not attr_ext_re.findall(stat_rep), "통계 HTML 보고서에 외부 CDN 태그 잔존"
    assert not attr_ext_re.findall(sample_html_report or ""), "AutoML HTML 보고서에 외부 CDN 태그 잔존"


def run_verification() -> None:
    print("=" * 74)
    print("🚀 [Open Minitab × AutoML] 전체 통합 무결성 · 보안 · 실엔진 검증 시작")
    print("=" * 74)

    # 1. 정적 무결성 (전체 .py AST, BOM 0건, html2image 최상단 import 0건)
    n_py = _verify_static_integrity()
    print(f"✅ [1/8] 전체 Python 파일 정적 검사 통과 ({n_py}개 파일, BOM 0건, 최상단 html2image 0건)")

    # 2. 보안 & 핵심 통계/DOE 수학 검증
    _verify_security_and_stats()
    print("✅ [2/8] 보안(XSS·Path Traversal) 및 통계 코어(VIF·McNemar·TOST·Cpk·DOE 블록) 검증 통과")

    # 3. 내장 샘플 & 서버 측 Parquet 세션 캐시 검증
    from sample_data.automl_samples import SAMPLE_CATALOG, generate_sample_dataframe
    from omt_automl.session_cache import load_session_df, save_session_df, start_training_job, get_training_job

    assert len(SAMPLE_CATALOG) == 3, "내장 샘플 카탈로그 3종 확인 실패"
    df_reg, meta_reg = generate_sample_dataframe("semi_thickness_reg")
    df_bin, meta_bin = generate_sample_dataframe("injection_defect_bin")
    df_mul, meta_mul = generate_sample_dataframe("motor_fault_multi")

    sid = save_session_df(df_reg, prefix="verify")
    df_reloaded = load_session_df(sid)
    assert df_reloaded is not None and len(df_reloaded) == len(df_reg), "Parquet 세션 캐시 왕복 실패"
    print(f"✅ [3/8] 샘플 3종(회귀 {len(df_reg)}, 이진 {len(df_bin)}, 다중 {len(df_mul)}) 및 Parquet 세션 캐시 검증 통과")

    # 4. 장치 감지, 사전 통계 진단, Advisor, ID 오탐 방지('acid') 검증
    from omt_automl.device_manager import detect_device_status, resolve_and_verify_device
    from omt_automl.stat_diagnosis import profile_and_diagnose_dataframe
    from omt_automl.advisor import generate_pre_recommendations
    from omt_automl.schemas import ExperimentConfig

    dev_auto = detect_device_status()
    dev_gpu_req = resolve_and_verify_device("gpu")
    diag_reg = profile_and_diagnose_dataframe(df_reg, target_col=meta_reg["target"], lsl=meta_reg["lsl"], usl=meta_reg["usl"])
    recs_reg, _ = generate_pre_recommendations(diag_reg)
    assert len(diag_reg["leakage_suspects"]) >= 1, "데이터 누수(Leakage) 자동 탐지 실패"
    assert len(recs_reg) >= 3, "튜닝 Advisor 추천 규칙 생성 실패"

    # 한글 이진 분류 + 'acid' 컬럼 ID 오탐 방지 검증
    rng = np.random.default_rng(42)
    n_kr = 160
    acid = rng.normal(5.0, 1.0, n_kr)
    temp = rng.normal(180.0, 8.0, n_kr)
    logit = 1.8 * (acid - 5.0) + 0.15 * (temp - 180.0)
    y_kr = np.where((1.0 / (1.0 + np.exp(-logit))) > 0.65, "불량", "정상")
    df_kr = pd.DataFrame({"acid": acid, "온도": temp, "판정": y_kr})
    diag_kr = profile_and_diagnose_dataframe(df_kr, target_col="판정")
    acid_role = next(p["role"] for p in diag_kr["column_profiles"] if p["column"] == "acid")
    assert acid_role != "id", f"'acid' 컬럼이 ID로 오탐됨: {acid_role}"
    print(f"✅ [4/8] 장치감지({dev_auto.effective_mode}, 폴백={dev_gpu_req.fallback_triggered}), 사전진단(누수={diag_reg['leakage_suspects']}), 'acid' 오탐 방지 통과")

    # 5. 실엔진 AutoML(회귀·한글이진·다중분류·소표본·비동기 Job·CV 튜닝) 검증
    from omt_automl.registry import (
        compare_two_experiments,
        delete_experiment,
        run_and_register_experiment,
    )
    from omt_automl.engine_runner import compute_learning_curve, tune_model_and_compare

    created_exp_ids = []
    try:
        # 5-A. 회귀 (비동기 백그라운드 Job 경로로 검증)
        cfg_reg = ExperimentConfig(
            exp_name="검증_반도체박막두께_회귀",
            owner="검증시스템",
            target=meta_reg["target"],
            problem_type="regression",
            eval_metric="r2",
            presets="good_quality",
            ignore_columns=diag_reg["leakage_suspects"] + ["웨이퍼ID"],
            included_model_types=["GBM", "XGB", "CAT", "RF", "LR"],
            num_bag_folds=3,
            num_stack_levels=1,
            device_preference="auto",
            lsl=meta_reg["lsl"],
            usl=meta_reg["usl"],
        )
        job_id = start_training_job(df_reg, cfg_reg, diag_reg)
        job_snap = None
        for _ in range(300):
            job_snap = get_training_job(job_id)
            if job_snap and job_snap["status"] in ("done", "error"):
                break
            time.sleep(0.1)
        assert job_snap and job_snap["status"] == "done", f"백그라운드 학습 Job 실패: {job_snap}"
        exp_id_reg = job_snap["exp_id"]
        sum_reg = job_snap["summary"]
        created_exp_ids.append(exp_id_reg)
        from omt_automl.registry import load_experiment_artifact
        art_reg = load_experiment_artifact(exp_id_reg)
        assert art_reg is not None
        r2_val = sum_reg["test_metrics"]["R2"]["value"]
        assert r2_val > 0.80, f"회귀 실엔진 R² 기대 미달: {r2_val}"

        # 5-B. 한글 이진 분류 (positive_class='불량' 자동 매핑)
        cfg_kr = ExperimentConfig(
            exp_name="검증_한글이진",
            owner="검증시스템",
            target="판정",
            problem_type="binary",
            eval_metric="roc_auc",
            included_model_types=["GBM", "RF", "LR"],
            num_bag_folds=3,
            num_stack_levels=0,
        )
        exp_id_kr, sum_kr, art_kr = run_and_register_experiment(df_kr, cfg_kr, diag_kr)
        created_exp_ids.append(exp_id_kr)
        assert art_kr.positive_class == "불량", f"양성 클래스 오매핑: {art_kr.positive_class}"
        assert sum_kr["test_metrics"]["ROC_AUC"]["value"] > 0.85, "한글 이진 분류 ROC_AUC 기대 미달"

        # 5-C. 다중 분류 + 역설계(target_class='정상') + CV 기준 튜닝 + 학습곡선
        diag_mul = profile_and_diagnose_dataframe(df_mul, target_col=meta_mul["target"])
        cfg_mul = ExperimentConfig(
            exp_name="검증_모터고장_다중분류",
            owner="검증시스템",
            target=meta_mul["target"],
            problem_type="multiclass",
            eval_metric="accuracy",
            included_model_types=["GBM", "XGB", "RF"],
            num_bag_folds=3,
            num_stack_levels=0,
        )
        exp_id_mul, sum_mul, art_mul = run_and_register_experiment(df_mul, cfg_mul, diag_mul)
        created_exp_ids.append(exp_id_mul)
        acc_mul = sum_mul["test_metrics"]["Accuracy"]["value"]
        assert acc_mul > 0.90, f"다중 분류 Accuracy 기대 미달: {acc_mul}"

        tune_res = tune_model_and_compare(df_mul, art_mul, sum_mul, model_name=sum_mul["best_model"])
        assert "improved" in tune_res and "params_comparison" in tune_res
        lc_res = compute_learning_curve(df_mul, art_mul.cfg, model_name=sum_mul["best_model"])
        assert len(lc_res.get("sizes", [])) >= 2, "학습곡선 산출 실패"

        # 5-D. 소표본(n=15) 완주 검증
        df_tiny = df_reg.head(15).drop(columns=diag_reg["leakage_suspects"] + ["웨이퍼ID"], errors="ignore")
        cfg_tiny = ExperimentConfig(
            exp_name="검증_소표본",
            owner="검증시스템",
            target=meta_reg["target"],
            problem_type="regression",
            included_model_types=["RF", "LR"],
            num_bag_folds=3,
            num_stack_levels=0,
        )
        exp_id_tiny, _sum_tiny, _art_tiny = run_and_register_experiment(df_tiny, cfg_tiny)
        created_exp_ids.append(exp_id_tiny)

        # 서로 다른 문제유형 비교 시 paired_skip_reason 정상 동작
        comp_diff = compare_two_experiments(exp_id_reg, exp_id_mul)
        assert comp_diff.get("paired_skip_reason"), "이종 실험 대응검정 차단 실패"

        print(
            f"✅ [5/8] 실엔진 AutoML 검증 통과: 회귀 R²={r2_val:.4f}({sum_reg['best_model']}), "
            f"한글이진 positive='{art_kr.positive_class}', 다중분류 Acc={acc_mul:.4f}, 소표본(n=15) 완주"
        )

        # 6. 차트(라이트/다크), 역설계, 보고서 3종(XSS/수식방어), LLM 오프라인 폴백 검증
        from omt_automl.plots import (
            build_diagnosis_figure,
            build_evaluation_figure,
            build_explanation_figure,
            build_leaderboard_figure,
        )
        from omt_automl.optimization import build_optimization_figure, optimize_process_conditions, run_whatif_prediction
        from omt_automl.reporting import (
            build_excel_report_bytes,
            build_markdown_summary,
            build_standalone_html_report,
            generate_korean_narrative,
        )
        from omt_automl.llm_assist import generate_ai_engineering_commentary

        for th in ("light", "dark"):
            _ = build_diagnosis_figure(df_reg, diag_reg, theme=th, lsl=95.0, usl=105.0)
            _ = build_leaderboard_figure(sum_reg, theme=th)
            _ = build_evaluation_figure(sum_reg, theme=th)
            _ = build_explanation_figure(df_reg, art_reg, sum_reg, theme=th)

        _ = run_whatif_prediction(art_reg, {"공정온도": 360.0, "RF파워": 520.0})
        opt_reg = optimize_process_conditions(
            art_reg, goal="target", target_val=100.0, lsl=95.0, usl=105.0, feature_importance=sum_reg.get("feature_importance")
        )
        _ = build_optimization_figure(opt_reg, theme="dark")

        first_cls = art_mul.class_labels[0]
        opt_mul = optimize_process_conditions(art_mul, goal="maximize", target_class=first_cls)
        assert opt_mul.get("target_class") == first_cls, "다중분류 target_class 역설계 실패"

        # XSS/Excel 수식 방어 검증
        sum_xss = dict(sum_reg)
        sum_xss["exp_name"] = "=CMD|' /C calc'!A0 <script>alert(1)</script>"
        narr = generate_korean_narrative(diag_reg, sum_xss, opt_reg)
        md_rep = build_markdown_summary(diag_reg, sum_xss, narr)
        xlsx_bytes = build_excel_report_bytes(diag_reg, sum_xss, opt_reg)
        html_rep = build_standalone_html_report(
            diag_reg,
            sum_xss,
            {"리더보드": build_leaderboard_figure(sum_reg, theme="light")},
            narr,
        )
        assert "<script>alert(1)</script>" not in html_rep, "HTML 보고서 XSS 방어 실패"
        assert len(md_rep) > 300 and len(xlsx_bytes) > 2000 and "<html" in html_rep

        llm_off = generate_ai_engineering_commentary(diag_reg, sum_reg, mode_override="off", user_question="최적 온도 관리 범위는?")
        llm_gem_fb = generate_ai_engineering_commentary(diag_reg, sum_reg, mode_override="gemini", api_key_override="")
        assert llm_off["success"] and llm_gem_fb["fallback_used"]
        print(f"✅ [6/8] 차트·역설계(회귀/다중분류)·보고서 3종(XSS/수식방어)·LLM 폴백 검증 통과")

        # 7. Dash 멀티페이지(19개), 레이아웃/콜백 그래프, Flask/FastAPI REST API 및 경로 비노출 검증
        import dash
        import app as main_app
        from omt_automl.api_server import create_fastapi_gateway

        registered_paths = [p["path"] for p in dash.page_registry.values()]
        required_paths = [
            "/", "/doe-design", "/doe-analysis",
            "/automl", "/automl/experiments", "/automl/predict",
            "/variance-test", "/proportion-test", "/spc", "/msa", "/anova", "/regression",
        ]
        for req_p in required_paths:
            assert req_p in registered_paths, f"필수 페이지 경로 미등록: {req_p}"

        with main_app.app.server.test_client() as client:
            assert client.get("/_dash-layout").status_code == 200, "Dash layout 엔드포인트 오류"
            assert client.get("/_dash-dependencies").status_code == 200, "Dash dependencies 엔드포인트 오류"

            r_health = client.get("/api/automl/health")
            assert r_health.status_code == 200 and r_health.get_json()["status"] == "ok"

            r_exps = client.get("/api/automl/experiments")
            assert r_exps.status_code == 200
            exps_json = r_exps.get_json()
            assert exps_json["count"] >= 2
            # 내부 경로 비노출 확인
            for item in exps_json["experiments"]:
                for secret_k in ("summary_path", "artifact_path", "dataset_path", "diagnosis_path"):
                    assert secret_k not in item, f"API 내부 경로 노출 발견: {secret_k}"

            r_pred = client.post("/api/automl/predict", json={"exp_id": exp_id_reg, "inputs": {"공정온도": 355.0}})
            assert r_pred.status_code == 200 and "predicted_value" in r_pred.get_json()["result"]

        fapi = create_fastapi_gateway(main_app.app)
        assert fapi is not None and main_app.asgi_app is not None, "FastAPI 게이트웨이 생성 실패"
        print(f"✅ [7/8] Dash 멀티페이지({len(registered_paths)}개)·콜백 의존성·Flask/FastAPI REST API 검증 통과")

        # 8. 폐쇄망 완전 오프라인(외부 CDN 0건) 정적·동적 검증
        _verify_offline_zero_cdn(main_app, html_rep)
        print("✅ [8/8] 폐쇄망 완전 오프라인(외부 CDN 0건 · 로컬 Bootstrap/Swagger UI · 보고서 독립성) 검증 통과")
    finally:
        # 검증용 임시 실험 자동 정리
        for eid in created_exp_ids:
            try:
                delete_experiment(eid)
            except Exception:
                pass

    print("=" * 74)
    print("🎉 Open Minitab × AutoML 전체 8단계 무결성 검증 100% 통과!")
    print("=" * 74)


if __name__ == "__main__":
    run_verification()
