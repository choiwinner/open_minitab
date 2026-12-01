# -*- coding: utf-8 -*-
"""
Open Minitab × AutoML 통합 패키지 (omt_automl)
"""

from omt_automl.schemas import ExperimentConfig, Recommendation
from omt_automl.device_manager import DeviceStatus, detect_device_status, resolve_and_verify_device
from omt_automl.stat_diagnosis import infer_column_roles, infer_problem_type, profile_and_diagnose_dataframe
from omt_automl.advisor import (
    generate_post_recommendations,
    generate_pre_recommendations,
    get_default_search_spaces,
    lint_and_estimate_config,
)
from omt_automl.engine_runner import TrainedExperimentArtifact, run_automl_experiment
from omt_automl.registry import (
    compare_two_experiments,
    delete_experiment,
    get_experiment_bundle,
    list_experiments,
    load_experiment_artifact,
    load_experiment_dataframe,
    run_and_register_experiment,
)
from omt_automl.optimization import (
    build_optimization_figure,
    optimize_process_conditions,
    run_whatif_prediction,
)
from omt_automl.reporting import (
    build_excel_report_bytes,
    build_markdown_summary,
    build_standalone_html_report,
    generate_korean_narrative,
)
from omt_automl.llm_assist import generate_ai_engineering_commentary

__all__ = [
    "ExperimentConfig",
    "Recommendation",
    "DeviceStatus",
    "detect_device_status",
    "resolve_and_verify_device",
    "infer_column_roles",
    "infer_problem_type",
    "profile_and_diagnose_dataframe",
    "generate_pre_recommendations",
    "generate_post_recommendations",
    "get_default_search_spaces",
    "lint_and_estimate_config",
    "TrainedExperimentArtifact",
    "run_automl_experiment",
    "run_and_register_experiment",
    "list_experiments",
    "get_experiment_bundle",
    "load_experiment_artifact",
    "load_experiment_dataframe",
    "delete_experiment",
    "compare_two_experiments",
    "run_whatif_prediction",
    "optimize_process_conditions",
    "build_optimization_figure",
    "generate_korean_narrative",
    "build_standalone_html_report",
    "build_markdown_summary",
    "build_excel_report_bytes",
    "generate_ai_engineering_commentary",
]
