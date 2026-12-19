# Decode speed over a saved llama-swap upstream log, then video memory of the
# processes now, without and during a reply of the model that llama-swap serves.
# usage: mem_and_speed.ps1 LOG
param([string]$Log)
"--- decode speed along the log (requests with 100+ tokens)"
Get-Content $Log | Select-String '^request' | ForEach-Object {
    if ($_.Line -match 'mpl-\w+-(\d+) .*prompt=(\d+).* gen=(\d+) .*decode_tps=([\d.]+).* prefill_tps=([\d.]+)' -and [int]$Matches[3] -ge 100) {
        "#{0} prompt={1} gen={2} decode={3} prefill={4}" -f $Matches[1], $Matches[2], $Matches[3], $Matches[4], $Matches[5] } } |
    ForEach-Object -Begin { $i = 0 } { if ($i++ % 5 -eq 0) { $_ } }
"--- other lines of the log"
Get-Content $Log | Select-String -NotMatch '^request|^save|^disk|^abort|^$' | Select-Object -First 12 | ForEach-Object { $_.Line.Substring(0, [math]::Min(170, $_.Line.Length)) }
function Show-Memory($when) {
    "--- $when"
    foreach ($kind in 'Dedicated Usage', 'Shared Usage') {
        $all = (Get-Counter "\GPU Process Memory(*)\$kind" -ErrorAction SilentlyContinue).CounterSamples | Sort-Object CookedValue -Descending
        $kind + ": " + (($all | Select-Object -First 6 | ForEach-Object { $id = ($_.InstanceName -split '_')[1]
                    "{0} {1:f0}" -f (Get-Process -Id $id -ErrorAction SilentlyContinue).Name, ($_.CookedValue / 1MB) }) -join ', ')
    }
}
Show-Memory 'model loaded or not, as it is now'
$job = Start-Job { curl.exe -s -m 80 -H 'Content-Type: application/json' -d '@E:\odana_tmp\story.json' http://127.0.0.1:8088/v1/chat/completions }
Start-Sleep 12
Show-Memory 'during a reply'
$clock = (Get-Counter '\GPU Engine(*engtype_Compute*)\Utilization Percentage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object CookedValue -gt 2
"compute engines: " + (($clock | ForEach-Object { "{0} {1:f0}%" -f (Get-Process -Id ($_.InstanceName -split '_')[1] -ErrorAction SilentlyContinue).Name, $_.CookedValue }) -join ', ')
Wait-Job $job -Timeout 60 | Out-Null
$up = Start-Job { curl.exe -s -N -m 3 http://127.0.0.1:8088/logs/stream/upstream }
Wait-Job $up -Timeout 8 | Out-Null
(Receive-Job $up | Select-String '^request' | Select-Object -Last 1).Line -replace ' tpot_p50.*', ''
