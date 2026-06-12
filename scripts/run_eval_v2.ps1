param(
    [ValidateSet("smoke", "rescore", "all")]
    [string]$Mode = "all",
    [string]$Python = "",
    [switch]$SkipTests,
    [switch]$NoHumanReview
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

function Invoke-Step {
    param(
        [string]$Name,
        [string[]]$CommandArgs
    )
    Write-Host ""
    Write-Host "==> $Name" -ForegroundColor Cyan
    & $Python @CommandArgs
}

function Get-HumanReviewArgs {
    if ($NoHumanReview) {
        return @()
    }
    return @("--make-human-review", "--overwrite-human-review")
}

if (-not $SkipTests) {
    Invoke-Step -Name "Run unit tests" -CommandArgs @(
        "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"
    )
}

if ($Mode -eq "smoke" -or $Mode -eq "all") {
    $SmokeArgs = @(
        "-B", "-m", "medical_llm_sft.eval.run",
        "--config", "configs/eval_smoke.yaml",
        "--mock"
    ) + (Get-HumanReviewArgs)
    Invoke-Step -Name "Run Evaluation v2 smoke report" -CommandArgs $SmokeArgs
}

if ($Mode -eq "rescore" -or $Mode -eq "all") {
    if (-not (Test-Path "reports/predictions.jsonl")) {
        throw "reports/predictions.jsonl not found. Sync or generate predictions before using --score-existing."
    }
    $RescoreArgs = @(
        "-B", "-m", "medical_llm_sft.eval.run",
        "--config", "configs/eval_v0.yaml",
        "--score-existing"
    ) + (Get-HumanReviewArgs)
    Invoke-Step -Name "Rescore synced Colab predictions with Evaluation v2" -CommandArgs $RescoreArgs
}

$ExpectedArtifacts = @(
    "reports/eval_metrics.csv",
    "reports/eval_metrics_by_group.csv",
    "reports/failure_cases.md",
    "reports/failure_case_summary.csv",
    "reports/figures/eval_comparison.png",
    "reports/figures/grouped_eval.png",
    "reports/smoke/eval_metrics.csv",
    "reports/smoke/eval_metrics_by_group.csv",
    "reports/smoke/failure_cases.md",
    "reports/smoke/failure_case_summary.csv",
    "reports/smoke/figures/eval_comparison.png",
    "reports/smoke/figures/grouped_eval.png"
)

if (-not $NoHumanReview) {
    $ExpectedArtifacts += @(
        "reports/human_review_template.csv",
        "reports/smoke/human_review_template.csv"
    )
}

Write-Host ""
Write-Host "==> Artifact check" -ForegroundColor Cyan
foreach ($Path in $ExpectedArtifacts) {
    if (Test-Path $Path) {
        $Item = Get-Item $Path
        Write-Host ("[ok]   {0} ({1} bytes)" -f $Path, $Item.Length)
    } else {
        Write-Host ("[miss] {0}" -f $Path) -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "Evaluation v2 workflow finished." -ForegroundColor Green
