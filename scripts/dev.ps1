param(
    [Parameter(Position = 0)]
    [ValidateSet("setup", "check", "test", "demo", "data", "eval", "eval-live", "bench", "quantize", "roofline", "cost", "slo", "up", "down", "audit", "step-test", "canary", "drift", "chaos", "report", "evidence", "clean")]
    [string]$Task = "check",
    [string]$Config = "bench/configs/smoke_vllm_qwen3_0.6b.yaml",
    [string]$Scenario = "node-loss",
    [string]$Target = "kind",
    [int]$Simulator = 0
)

$ErrorActionPreference = "Stop"

$wslCmd = @"
set -euo pipefail
export PATH="\$HOME/.local/bin:\$HOME/.local/go/bin:\$HOME/go/bin:\$PATH"
export UV_PROJECT_ENVIRONMENT="\$HOME/.venvs/engineroom-vllm"
cd /mnt/d/dev/pro/career-projects/engineroom
make $Task CONFIG="$Config" SCENARIO="$Scenario" TARGET="$Target" SIMULATOR="$Simulator"
"@

$b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($wslCmd))
wsl -d Ubuntu -- bash -lc "echo $b64 | base64 -d | bash"
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
