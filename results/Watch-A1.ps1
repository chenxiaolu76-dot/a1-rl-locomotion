param(
    [ValidateSet("course", "flat", "cpg", "course-flat", "ramp")]
    [string]$Scene = "course",
    [switch]$Setup
)
$ErrorActionPreference = "Stop"
$app = Join-Path (Split-Path -Parent $PSScriptRoot) "a1-rl"
$viewer = Join-Path $PSScriptRoot "watch_a1.py"
$conda = (Get-Command conda.exe -ErrorAction Stop).Source
$envs = (& $conda env list --json | ConvertFrom-Json).envs
$prefix = $envs | Where-Object { (Split-Path -Leaf $_) -eq "a1-rl" } | Select-Object -First 1
if ($Setup) {
    if (-not $prefix) {
        & $conda env create -f (Join-Path $app "environment.yml") -y
        if ($LASTEXITCODE -ne 0) { throw "Conda environment creation failed." }
    }
    & $conda run --no-capture-output -n a1-rl python -m pip install "torch==2.6.0+cpu" --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed." }
    & $conda run --no-capture-output -n a1-rl python -m pip install -r (Join-Path $app "requirements-rl.txt")
    if ($LASTEXITCODE -ne 0) { throw "Project dependency installation failed." }
} elseif (-not $prefix) {
    throw "Run this script with -Setup once to install the a1-rl environment."
}
$options = @($Scene)
if ($Scene -eq "course-flat") { $options = @("course", "--slope", "0") }
if ($Scene -eq "ramp") {
    $viewer = Join-Path $PSScriptRoot "watch_ramp.py"
    $options = @()
}
& $conda run --no-capture-output -n a1-rl python $viewer @options
if ($LASTEXITCODE -ne 0) { throw "Viewer exited with code $LASTEXITCODE." }
