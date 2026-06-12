param(
    [ValidateSet("init", "summarize", "all")]
    [string]$Mode = "all",
    [string]$Python = "",
    [switch]$Overwrite
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectRoot = Resolve-Path (Join-Path $ScriptDir "..")
Set-Location $ProjectRoot

if ([string]::IsNullOrWhiteSpace($Python)) {
    $VenvPython = Join-Path $ProjectRoot ".venv-py311\Scripts\python.exe"
    if (Test-Path $VenvPython) {
        $Python = $VenvPython
    } else {
        $Python = "python"
    }
}

$env:PYTHONDONTWRITEBYTECODE = "1"

function Invoke-HumanReview {
    param([string[]]$CommandArgs)
    & $Python @CommandArgs
}

if ($Mode -eq "init" -or $Mode -eq "all") {
    $InitArgs = @(
        "-B", "-m", "medical_llm_sft.eval.human_review",
        "--init",
        "--template", "reports/human_review_template.csv",
        "--completed", "reports/human_review_completed.csv"
    )
    if ($Overwrite) {
        $InitArgs += "--overwrite"
    }
    Invoke-HumanReview -CommandArgs $InitArgs
}

if ($Mode -eq "summarize" -or $Mode -eq "all") {
    $SummaryArgs = @(
        "-B", "-m", "medical_llm_sft.eval.human_review",
        "--summarize",
        "--completed", "reports/human_review_completed.csv",
        "--summary", "reports/human_review_summary.csv"
    )
    Invoke-HumanReview -CommandArgs $SummaryArgs
}

Write-Host ""
Write-Host "Human review workflow finished." -ForegroundColor Green
