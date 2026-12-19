# bge-m3 on the CPU against the GPU: one search query, and a document of 40
# chunks (~450 tokens each). Own llama-server on another port, nothing shared
# with llama-swap.
$chunk = (1..60 | ForEach-Object { "Bu bolum $_ numarali raftaki kutularin durumunu anlatir." }) -join ' '
foreach ($mode in @(@('gpu', '99'), @('cpu', '0'))) {
  $extra = if ($mode[0] -eq 'cpu') { @('--device', 'none') } else { @() }
  $p = Start-Process E:\local-llm\bin\llama-server.exe -WindowStyle Hidden -PassThru -ArgumentList (@('-m', 'E:\local-llm\models\bge-m3\bge-m3-q4_k_m.gguf', '--port', '5991', '--embedding', '--pooling', 'cls', '-c', '8192', '-b', '2048', '-ub', '2048', '-ngl', $mode[1]) + $extra)
  for ($i = 0; $i -lt 60; $i++) { try { Invoke-RestMethod http://127.0.0.1:5991/health | Out-Null; break } catch { Start-Sleep -Milliseconds 500 } }
  $q = @{ input = @('raf 12 hangi kutuda') } | ConvertTo-Json
  $d = @{ input = @(1..40 | ForEach-Object { "$_ $chunk" }) } | ConvertTo-Json
  Invoke-RestMethod http://127.0.0.1:5991/v1/embeddings -Method Post -ContentType application/json -Body $q | Out-Null
  $tq = (Measure-Command { Invoke-RestMethod http://127.0.0.1:5991/v1/embeddings -Method Post -ContentType application/json -Body $q }).TotalSeconds
  $r = $null
  $td = (Measure-Command { $script:r = Invoke-RestMethod http://127.0.0.1:5991/v1/embeddings -Method Post -ContentType application/json -Body $d -TimeoutSec 300 }).TotalSeconds
  '{0}: query {1:N3} s, 40 chunks ({2} tokens) {3:N1} s' -f $mode[0], $tq, $script:r.usage.prompt_tokens, $td
  Stop-Process -Id $p.Id -Force; Start-Sleep 1
}
