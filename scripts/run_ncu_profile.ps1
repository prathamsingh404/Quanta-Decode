param (
    [Parameter(Mandatory)][string]$Weights,
    [Parameter(Mandatory)][string]$Tensor,
    [string]$OutputFile = "telemetry_ncu_report.txt",
    [string]$Python,
    [string]$Ncu = "ncu"
)
$ErrorActionPreference = "Stop"
$profiler = (Get-Command $Ncu -CommandType Application).Source
if (-not $Python) {
    $projectPython = Join-Path $PSScriptRoot "../.venv/Scripts/python.exe"
    $Python = if (Test-Path -LiteralPath $projectPython) { $projectPython } else { "python" }
}
& $profiler --kernel-name 'regex:gemv' --launch-count 1 --csv --page raw --log-file $OutputFile $Python -m benchmarks.bench_gemv_latency --weights $Weights --tensor $Tensor
exit $LASTEXITCODE
