# Interleaved A/B decode benchmark (RESEARCH 21): runs each environment
# setting in turn, Rounds times, so clock and thermal drift hit all settings
# alike; prints every run and the median tok/s per setting.
# usage: bench_ab.ps1 -Exe X.exe -Var ODANA_VK_SUBMIT_FIRST -Values 0,128 [-Rounds 3] [-Tokens 300]
param([string]$Exe = "E:\odana_tmp\odana_vk_dm.exe", [string]$Var, [string[]]$Values,
      [int]$Rounds = 3, [int]$Tokens = 300,
      [string]$Model = "E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf",
      [string[]]$Extra = @("--kv-q8"))
$prompt = "The quick brown fox jumps over the lazy dog. " * 620
$results = @{}
foreach ($v in $Values) { $results[$v] = @() }
for ($r = 0; $r -lt $Rounds; ++$r) {
  foreach ($v in $Values) {
    Set-Item -Path "Env:$Var" -Value $v
    $line = & $Exe $Model $prompt $Tokens --raw --vulkan --fast @Extra 2>&1 | Select-String "tok/s"
    $tps = [double]([regex]::Match("$line", "generated \d+ tok, ([\d.]+) tok/s").Groups[1].Value)
    $results[$v] += $tps
    "round $r $Var=$v  $tps tok/s"
  }
}
Remove-Item -Path "Env:$Var" -ErrorAction SilentlyContinue
foreach ($v in $Values) {
  $sorted = $results[$v] | Sort-Object
  "median $Var=$v : {0:N2} tok/s  (runs: {1})" -f $sorted[[int][math]::Floor($sorted.Count / 2)], ($results[$v] -join ", ")
}
