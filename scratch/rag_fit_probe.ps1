# Does a document search (bge-m3 on the GPU) fit next to Inkling at 96K?
# Loads inkling-2-mini, then embeds, then chats again; prints dedicated and
# shared GPU memory and the reply times at each point.
$b = 'http://192.168.1.155:8088'
function Show-Gpu($label) {
  $d = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum
  $s = (Get-Counter '\GPU Adapter Memory(*)\Shared Usage').CounterSamples | Measure-Object CookedValue -Maximum
  '{0,-34} dedicated {1:N2} GB, shared {2:N2} GB' -f $label, ($d.Maximum / 1GB), ($s.Maximum / 1GB)
}
function Send-Json($path, $body) {
  $t = [Diagnostics.Stopwatch]::StartNew()
  $r = Invoke-RestMethod "$b$path" -Method Post -ContentType 'application/json' -Body ($body | ConvertTo-Json -Depth 6) -TimeoutSec 300
  "   $path $($body.model): $([math]::Round($t.Elapsed.TotalSeconds, 2)) s"
  $script:last = $r
}
$chat = @{ model = 'inkling-2-mini'; max_tokens = 200; temperature = 0; messages = @(@{ role = 'user'; content = 'Count from 1 to 60.' }) }
$embed = @{ model = 'bge-m3-embed'; input = @('kedi mamasi', 'raf ve kutu notlari') }
Invoke-RestMethod "$b/unload" | Out-Null; Start-Sleep 2
Show-Gpu 'empty'
Send-Json '/v1/chat/completions' $chat
Send-Json '/v1/chat/completions' $chat
Show-Gpu 'inkling 96K'
Send-Json '/v1/embeddings' $embed
Show-Gpu 'inkling 96K + bge-m3'
Send-Json '/v1/chat/completions' $chat
Send-Json '/v1/embeddings' $embed
Show-Gpu 'after both again'
