# One RGP capture of an odana_vk bench phase (RESEARCH 11.14 / 19).
# Starts RadeonDeveloperPanelCLI (dispatch auto-capture after DelayMs), then
# odana_vk --bench; both must overlap, the bench keeps the process alive.
# usage: rgp_capture.ps1 -Out X.rgp -Model M.gguf -DelayMs N [-Dispatches K]
#   [-Exe odana_vk.exe] [-Prompt text] odana args...
# The bench refills --depth before every repetition, so a decode phase at depth
# is short; for decode at depth use generation mode instead (long -Prompt,
# then max_new_tokens as the first odana arg). Writes X.rgp.qpc.txt with the
# run's QPC start/end, which scratch/rgp_period.py uses to place the capture.
param(
  [string]$Out, [string]$Model, [int]$DelayMs, [int]$Dispatches = 2500,
  [string]$Exe = "E:\odana_tmp\rgp_main\odana_vk.exe", [string]$Prompt = "x",
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$panel = "E:\tools\rdts\suite\RadeonDeveloperToolSuite-2026-10-02-1872\RadeonDeveloperPanelCLI.exe"
$log = "$Out.panel.txt"
$p = Start-Process -FilePath $panel -PassThru -WindowStyle Hidden -RedirectStandardOutput $log `
  -RedirectStandardError "$log.err" -ArgumentList @(
    "-m", "profiling", "-p", "odana_vk", "--rgp-auto-capture=dispatch:1:$Dispatches",
    "--rgp-auto-capture-delay", "$DelayMs", "--rgp-counter-collection",
    "--rgp-sqtt-buffer-size", "high", "-o", $Out)
Start-Sleep -Seconds 3
# QPC ticks around the run; rgp_period.py places the capture with them.
$qpc0 = [Diagnostics.Stopwatch]::GetTimestamp()
& $Exe $Model $Prompt @Rest 2>&1 | Select-String "backend|pp512|tg128|tok/s|tokens"
$qpc1 = [Diagnostics.Stopwatch]::GetTimestamp()
"qpc start {0} end {1} freq {2}" -f $qpc0, $qpc1, [Diagnostics.Stopwatch]::Frequency | Tee-Object -FilePath "$Out.qpc.txt"
# A panel still waiting for a capture after the target exited was followed by
# a DPC_WATCHDOG_VIOLATION bugcheck (RESEARCH 19): stop it at once unless it
# is already dumping a finished trace.
$PanelGraceMs = 5000  # time for the panel to report "Dumping" after the exe ends
if (-not $p.WaitForExit($PanelGraceMs)) {
  if (Select-String -Path $log -Pattern "Dumping trace data|Trace saved" -Quiet) {
    if (-not $p.WaitForExit(120000)) { Stop-Process -Id $p.Id -Force; "panel timed out while dumping" }
  } else { Stop-Process -Id $p.Id -Force; "capture never started; panel stopped" }
}
Get-Content $log -Tail 5
if (Test-Path $Out) { "capture: {0:N1} MB" -f ((Get-Item $Out).Length / 1MB) } else { "no capture file" }
