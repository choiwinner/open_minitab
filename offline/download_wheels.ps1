# ==============================================================================
# 사내 폐쇄망 반입용 Python Wheel 패키지 일괄 다운로드 스크립트 (offline/download_wheels.ps1)
# - 외부 인터넷이 연결된 PC에서 실행하여 wheelhouse/ 폴더에 .whl 파일들을 수집합니다.
# - 이후 프로젝트 폴더 전체를 압축하여 사내 서버로 복사한 뒤:
#   .venv\Scripts\pip.exe install --no-index --find-links=./wheelhouse -r requirements.txt
# ==============================================================================

$ErrorActionPreference = "Stop"
$WheelDir = Join-Path $PSScriptRoot "..\wheelhouse"
New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null

Write-Host "[1/2] 기본 필수 패키지 Wheel 다운로드 중..." -ForegroundColor Cyan
pip download -r (Join-Path $PSScriptRoot "..\requirements.txt") -d $WheelDir

Write-Host "[2/2] 멀티유저 FastAPI/Uvicorn 및 AutoGluon Tabular (상업용 안전 버전) Wheel 다운로드 안내:" -ForegroundColor Green
Write-Host "필요 시 아래 명령의 주석을 해제하여 함께 다운로드하세요:"
Write-Host "  pip download fastapi uvicorn autogluon.tabular -d $WheelDir"
Write-Host "완료! 다운로드 경로: $WheelDir" -ForegroundColor Yellow
