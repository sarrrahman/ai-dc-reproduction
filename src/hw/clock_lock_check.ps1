# Run from the repo root in Administrator PowerShell:
#   .\src\hw\clock_lock_check.ps1 -Freqs <low>,<high>   (values from: nvidia-smi -q -d SUPPORTED_CLOCKS)
param([Parameter(Mandatory)][int[]]$Freqs)
$out = "results\logs\week1_pc_checks"
New-Item -ItemType Directory -Force -Path $out | Out-Null
nvidia-smi | Tee-Object "$out\nvidia_smi_idle.txt"
nvidia-smi -q -d SUPPORTED_CLOCKS | Out-File "$out\supported_clocks.txt"
nvidia-smi -q -d "POWER,TEMPERATURE" | Out-File "$out\power_temp_limits.txt"
$log = @()
try {
    foreach ($f in $Freqs) {
        $sw = [Diagnostics.Stopwatch]::StartNew()
        $msg = nvidia-smi -lgc "$f,$f"
        $sw.Stop()
        Start-Sleep -Milliseconds 500
        $actual = nvidia-smi --query-gpu=clocks.gr --format="csv,noheader,nounits"
        $log += "target=$f actual=$actual exit=$LASTEXITCODE cmd_ms=$([math]::Round($sw.Elapsed.TotalMilliseconds,1)) $msg"
    }
} finally {
    nvidia-smi -rgc
    $log | Tee-Object "$out\clock_lock_test.txt"
}
# Idle clocks can sit below the lock; repeat the reading under load before calling it failed.
