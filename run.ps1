# run.ps1 -Minutes 4 -Objective "..." : живой запуск бота, короткий журнал и лист кадров. Игра должна стоять на паузе.
param([double]$Minutes = 4, [string]$Objective = "", [string]$Game = "fnaf", [string]$Guide = "guides/west_arcade.txt")
Set-Location $PSScriptRoot
$env:GEMINI_API_KEY = [Environment]::GetEnvironmentVariable('GEMINI_API_KEY', 'User')
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONDONTWRITEBYTECODE = '1'
python play.py --game $Game --control --now --minutes $Minutes --objective $Objective --guide $Guide 2>&1 |
  Select-String '"look"|"way"|"tap": "|flee|back_off|slide|pause|Остановлено|Error|File' | ForEach-Object {
    $_.Line -replace '\\n\s*','' -replace '\\"','' -replace ', ?tab: null','' -replace ', ?objective: null','' `
      -replace '"event": ','' -replace ', "error": null','' -replace 'HTTP 503.*','503"}' -replace ', "turn"','' -replace '"raw": ','' }
python runs/sheet.py
