# Dedicated video memory per process and in total. usage: desktop_vram.ps1 [SAMPLES]
param([int]$Samples = 1)
for ($i = 0; $i -lt $Samples; $i++) {
    $all = (Get-Counter '\GPU Process Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Where-Object CookedValue -gt 20MB
    $adapter = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Maximum).Maximum / 1MB
    "{0} adapter {1:f0} MB: {2}" -f (Get-Date -Format HH:mm:ss), $adapter, (($all | Sort-Object CookedValue -Descending | ForEach-Object {
                "{0} {1:f0}" -f (Get-Process -Id ($_.InstanceName -split '_')[1] -ErrorAction SilentlyContinue).Name, ($_.CookedValue / 1MB) }) -join ', ')
    if ($i + 1 -lt $Samples) { Start-Sleep 2 }
}
