# One RGP capture of an odana_vk bench phase (RESEARCH 11.14 / 19).
# Starts RadeonDeveloperPanelCLI (dispatch auto-capture after DelayMs), then
# odana_vk --bench; both must overlap, the bench keeps the process alive.
# usage: rgp_capture.ps1 -Out X.rgp -Model M.gguf -DelayMs N [-Dispatches K]
#   [-Exe odana_vk.exe] [-Prompt text] [-Process name] [-InstrTrace] odana args...
# -Process: the panel's process filter (default odana_vk; the MoE harness is
# odana_kernel_check, then -Model is W.gguf and -Prompt X.bin).
# -InstrTrace: instruction-level SQTT (RGP GUI only; rgp_analyze.py ignores it).
# The bench refills --depth before every repetition, so a decode phase at depth
# is short; for decode at depth use generation mode instead (long -Prompt,
# then max_new_tokens as the first odana arg). Writes X.rgp.qpc.txt with the
# run's QPC start/end, which scratch/rgp_period.py uses to place the capture.
[CmdletBinding(PositionalBinding = $false)]  # odana args never bind to -Process etc.
param(
  [string]$Out, [string]$Model, [int]$DelayMs, [int]$Dispatches = 2500,
  [string]$Exe = "E:\odana_tmp\rgp_main\odana_vk.exe", [string]$Prompt = "x",
  [string]$Process = "odana_vk", [switch]$InstrTrace, [int]$TimeoutS = 300,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$panel = "E:\tools\rdts\suite\RadeonDeveloperToolSuite-2026-10-02-1872\RadeonDeveloperPanelCLI.exe"
$log = "$Out.panel.txt"
$traceArgs = @()
if ($InstrTrace) { $traceArgs = @("--rgp-instruction-tracing") }
$panelArgs = @(
  "-m", "profiling", "-p", $Process, "--rgp-auto-capture=dispatch:1:$Dispatches",
  "--rgp-auto-capture-delay", "$DelayMs", "--rgp-counter-collection",
  "--rgp-sqtt-buffer-size", "high", "-o", $Out) + $traceArgs
$p = Start-Process -FilePath $panel -PassThru -WindowStyle Hidden -RedirectStandardOutput $log `
  -RedirectStandardError "$log.err" -ArgumentList $panelArgs
Start-Sleep -Seconds 3
# QPC ticks around the run; rgp_period.py places the capture with them.
$qpc0 = [Diagnostics.Stopwatch]::GetTimestamp()
# Watchdog: the target runs as its own process; past TimeoutS (a capture once
# hung it) the panel is stopped first, then the target.
$quoted = @($Model, $Prompt) + $Rest | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
$exeLog = "$Out.exe.txt"
$t = Start-Process -FilePath $Exe -ArgumentList $quoted -PassThru -NoNewWindow `
  -RedirectStandardOutput $exeLog -RedirectStandardError "$exeLog.err"
if (-not $t.WaitForExit($TimeoutS * 1000)) {
  Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  Start-Sleep -Seconds 2
  Stop-Process -Id $t.Id -Force -ErrorAction SilentlyContinue
  "target timed out after $TimeoutS s; panel and target stopped"
}
Get-Content $exeLog, "$exeLog.err" -ErrorAction SilentlyContinue |
  Select-String "backend|pp512|tg128|tok/s|tokens|decode-loop|ok on"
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
