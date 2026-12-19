# Does a context size fit the GPU, and what does depth cost? Starts
# odana_server.exe directly (no llama-swap), sends one long prompt and one
# follow-up, and prints GPU memory, timings and prefix reuse.
# Usage: ctx_fit_probe.ps1 -Model FILE -Ctx 98304 -Words 60000
# Numbers in the prompt also exercise the inkling2 number pre-tokenizer.
param([string]$Model, [int]$Ctx = 98304, [int]$Lines = 4000, [int]$Port = 18555)
$ErrorActionPreference = 'Stop'
$log = "$env:TEMP\ctx_fit_probe"
function Get-GpuGb {
  # Dedicated = VRAM, Shared = system memory spill (should stay near zero)
  $d = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum).Sum / 1GB
  $s = ((Get-Counter '\GPU Adapter Memory(*)\Shared Usage').CounterSamples | Measure-Object CookedValue -Sum).Sum / 1GB
  "dedicated={0:N2} GB shared={1:N2} GB" -f $d, $s
}
"before: $(Get-GpuGb)"
$p = Start-Process E:\local-llm\bin\odana_server.exe -PassThru -NoNewWindow -RedirectStandardError "$log.err" -RedirectStandardOutput "$log.out" -ArgumentList $Model, '--host', '127.0.0.1', '--port', $Port, '--vulkan', '--fast', '--kv-q8', '--ctx', $Ctx, '--max-tokens', '16384'
try {
  $base = "http://127.0.0.1:$Port"
  for ($i = 0; $i -lt 120; $i++) {
    if ($p.HasExited) { Get-Content "$log.err" -Tail 10; throw 'server exited' }
    try { Invoke-RestMethod "$base/v1/models" -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 1 }
  }
  "loaded: $(Get-GpuGb)"
  $text = (1..$Lines | ForEach-Object { "record $_ has value $(($_ * 7919) % 1000)" }) -join "`n"
  $messages = @(@{ role = 'user'; content = "$text`n`nWhat value does record 1234 have? Answer with the number only." })
  foreach ($turn in 1, 2) {
    $body = @{ model = 'x'; messages = $messages; max_tokens = 400; temperature = 0 } | ConvertTo-Json -Depth 6
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $r = Invoke-RestMethod "$base/v1/chat/completions" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 900
    "turn $turn ({0:N1} s) answer=[{1}] usage={2}" -f $sw.Elapsed.TotalSeconds, $r.choices[0].message.content, ($r.usage | ConvertTo-Json -Compress -Depth 5)
    $messages += @{ role = 'assistant'; content = $r.choices[0].message.content }
    $messages += @{ role = 'user'; content = 'And record 2047? Number only.' }
  }
  "expected: $((1234 * 7919) % 1000) then $((2047 * 7919) % 1000)"
  "after: $(Get-GpuGb)"
  Get-Content "$log.err" -Tail 12
} finally { if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force } }
