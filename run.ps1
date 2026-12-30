$pythonExe = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path $pythonExe)) { $pythonExe = 'python' }
$env:PYTHONUTF8 = '1'
& $pythonExe -B (Join-Path $PSScriptRoot 'run_agtnet.py') @args
exit $LASTEXITCODE
