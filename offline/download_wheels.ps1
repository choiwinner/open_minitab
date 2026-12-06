# ==============================================================================
# 사내 폐쇄망 반입용 Python Wheel 패키지 일괄 다운로드 스크립트 (offline/download_wheels.ps1)
# - 외부 인터넷이 연결된 PC에서 실행하여 wheelhouse/ 폴더에 .whl 파일들을 수집합니다.
# - 프로젝트 .venv의 Python 버전(예: 3.12)에 맞춰 자동으로 호환 Wheel을 다운로드합니다.
# - 프론트엔드 정적 자산(Bootstrap 5.3.1 CSS, Swagger UI)은 저장소에 로컬 내장되어
#   있어 별도 CDN 없이 동작합니다.
#
# 실행 예시 (PowerShell 실행 정책 우회):
#   powershell -ExecutionPolicy Bypass -File offline\download_wheels.ps1
#   powershell -ExecutionPolicy Bypass -File offline\download_wheels.ps1 -PythonVersion 3.12
#   powershell -ExecutionPolicy Bypass -File offline\download_wheels.ps1 -IncludeAutoGluon
#
# 폐쇄망 PC 반입 후 오프라인 설치:
#   uv pip install --no-index --find-links ./wheelhouse -r requirements.txt
#   (또는 .venv\Scripts\pip.exe install --no-index --find-links=./wheelhouse -r requirements.txt)
# ==============================================================================

param(
    [string]$PythonVersion = "",
    [switch]$IncludeAutoGluon
)

$ErrorActionPreference = "Stop"
$RootDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$ReqFile = Join-Path $RootDir "requirements.txt"
$WheelDir = Join-Path $RootDir "wheelhouse"
$VenvPy = Join-Path $RootDir ".venv\Scripts\python.exe"
New-Item -ItemType Directory -Force -Path $WheelDir | Out-Null

Write-Host "[1/3] 로컬 오프라인 정적 자산(Bootstrap / Swagger UI) 존재 여부 확인 중..." -ForegroundColor Cyan
$RequiredStatic = @(
    "assets\00_bootstrap.min.css",
    "offline\static\swagger-ui\swagger-ui.css",
    "offline\static\swagger-ui\swagger-ui-bundle.js"
)
foreach ($rel in $RequiredStatic) {
    $full = Join-Path $RootDir $rel
    if (-not (Test-Path $full)) {
        throw "필수 오프라인 정적 자산이 누락되었습니다: $rel"
    }
}
Write-Host "  -> 정적 자산 3종 확인 완료 (외부 CDN 불필요)" -ForegroundColor Green

function Invoke-WheelDownload {
    param([string[]]$Packages)

    # 1) 사용자가 특정 Python 버전을 명시한 경우 (예: -PythonVersion 3.12)
    if ($PythonVersion -ne "") {
        Write-Host "  -> 지정 Python $PythonVersion (win_amd64) 기준 바이너리 Wheel 다운로드" -ForegroundColor Yellow
        & pip download --python-version $PythonVersion --platform win_amd64 --implementation cp --only-binary=:all: @Packages -d $WheelDir
        if ($LASTEXITCODE -ne 0) { throw "pip download 실패 (Python $PythonVersion)" }
        return
    }

    # 2) 프로젝트 .venv가 존재하면 .venv의 Python 버전과 100% 일치시켜 다운로드
    if (Test-Path $VenvPy) {
        $venvVerStr = (& $VenvPy -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')").Trim()
        Write-Host "  -> 프로젝트 .venv 감지 (Python $venvVerStr)" -ForegroundColor Green

        # uv로 생성된 .venv에는 pip가 기본 미포함일 수 있으므로 자동 확인·준비
        & $VenvPy -m pip --version 2>$null | Out-Null
        if ($LASTEXITCODE -ne 0) {
            $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
            if ($uvCmd) {
                Write-Host "  -> .venv 내부에 pip가 없어 uv로 pip를 자동 준비합니다..." -ForegroundColor Yellow
                & uv pip install --python $VenvPy pip
            } else {
                & $VenvPy -m ensurepip --upgrade 2>$null | Out-Null
            }
        }

        & $VenvPy -m pip --version 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) {
            & $VenvPy -m pip download @Packages -d $WheelDir
            if ($LASTEXITCODE -ne 0) { throw ".venv pip download 실패" }
            return
        }

        # .venv 내부 pip 준비 실패 시 전역 pip로 .venv 버전 지정 폴백
        Write-Host "  -> 전역 pip를 사용하여 Python $venvVerStr (win_amd64) 호환 Wheel로 다운로드합니다." -ForegroundColor Yellow
        & pip download --python-version $venvVerStr --platform win_amd64 --implementation cp --only-binary=:all: @Packages -d $WheelDir
        if ($LASTEXITCODE -ne 0) { throw "전역 pip download 폴백 실패" }
        return
    }

    # 3) .venv가 없는 경우 전역 pip 사용 (폐쇄망 PC Python 버전과 일치 필요)
    Write-Host "  -> 주의: .venv가 없어 전역 pip 기준으로 다운로드합니다. 폐쇄망 PC의 Python 버전이 다르면 -PythonVersion 3.12 옵션을 지정하세요." -ForegroundColor Yellow
    & pip download @Packages -d $WheelDir
    if ($LASTEXITCODE -ne 0) { throw "전역 pip download 실패" }
}

Write-Host "[2/3] 필수 패키지 Wheel 다운로드 중 (Dash/Plotly/AutoML/FastAPI/Uvicorn 포함)..." -ForegroundColor Cyan
Invoke-WheelDownload -Packages @("-r", $ReqFile)

if ($IncludeAutoGluon) {
    Write-Host "[3/3] 선택 패키지(AutoGluon Tabular) Wheel 다운로드 중..." -ForegroundColor Cyan
    Invoke-WheelDownload -Packages @("autogluon.tabular")
} else {
    Write-Host "[3/3] 선택 패키지(AutoGluon Tabular) 안내:" -ForegroundColor Green
    Write-Host "  필요 시 -IncludeAutoGluon 옵션을 붙여 함께 다운로드하세요:"
    Write-Host "  powershell -ExecutionPolicy Bypass -File offline\download_wheels.ps1 -IncludeAutoGluon"
}

Write-Host "완료! 다운로드 경로: $WheelDir" -ForegroundColor Yellow
