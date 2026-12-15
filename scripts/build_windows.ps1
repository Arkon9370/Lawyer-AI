$ErrorActionPreference = 'Stop'
$Script = Join-Path $PSScriptRoot 'build.py'
if ($env:PYTHON) {
    & $env:PYTHON $Script @args
} else {
    & py -3.12 $Script @args
}
exit $LASTEXITCODE
