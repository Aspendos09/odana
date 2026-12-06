# Interleaved A/B decode benchmark of several executables (RESEARCH 21): runs
# each exe in turn, Rounds times, so clock and thermal drift hit all alike;
# prints every run and the median tok/s per exe.
# usage: bench_exe_ab.ps1 -Exes A.exe,B.exe [-Rounds 5] [-Tokens 300]
param([string[]]$Exes, [int]$Rounds = 5, [int]$Tokens = 300,
      [string]$Model = "E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf",
      [string[]]$Extra = @("--kv-q8"))
$prompt = "The quick brown fox jumps over the lazy dog. " * 620
$results = @{}
foreach ($e in $Exes) { $results[$e] = @() }
for ($r = 0; $r -lt $Rounds; ++$r) {
  foreach ($e in $Exes) {
    $line = & $e $Model $prompt $Tokens --raw --vulkan --fast @Extra 2>&1 | Select-String "tok/s"
    $tps = [double]([regex]::Match("$line", "generated \d+ tok, ([\d.]+) tok/s").Groups[1].Value)
    $results[$e] += $tps
    "round $r $e  $tps tok/s"
  }
}
foreach ($e in $Exes) {
  $sorted = $results[$e] | Sort-Object
  "median $e : {0:N2} tok/s  (runs: {1})" -f $sorted[[int][math]::Floor($sorted.Count / 2)], ($results[$e] -join ", ")
}
