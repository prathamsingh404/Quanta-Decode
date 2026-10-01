# Quanta-Decode: Automated Nsight Compute (ncu) Profiling Script
Param (
    [string]$KernelName = "nvfp4_gemv_cuda_core_kernel",
    [string]$OutputFile = "telemetry_ncu_report.txt"
)

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Running Nsight Compute Profiling on Quanta-Decode GEMV" -ForegroundColor Cyan
Write-Host " Target Architecture: NVIDIA Blackwell (B200 / SM100 / SM120)" -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

$ncuPath = "ncu"

$metrics = @(
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_mem_throttle_per_warp_active.pct",
    "smsp__warp_issue_stalled_instruction_fetch_per_warp_active.pct",
    "launch__registers_per_thread"
) -join ","

$cmd = "$ncuPath --kernel-name $KernelName --metrics $metrics python benchmarks/bench_gemv_latency.py > $OutputFile"
Write-Host "Executing: $cmd" -ForegroundColor Yellow

try {
    Invoke-Expression $cmd
    Write-Host "Profiling completed. Parsing telemetry with Gemini Argon co-pilot..." -ForegroundColor Green
    python -c "from quanta_decode.telemetry.ncu_analyzer import NCUTelemetryAnalyzer; import sys; report = open('$OutputFile').read(); analyzer = NCUTelemetryAnalyzer(); metrics = analyzer.parse_ncu_text_report(report); advice = analyzer.generate_argon_advice(metrics); print('\n'.join(advice))"
} catch {
    Write-Warning "NCU command not available in current PATH. Telemetry mock analysis can be run directly via quanta_decode.telemetry.ncu_analyzer."
}

