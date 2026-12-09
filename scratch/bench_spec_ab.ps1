# Interleaved A/B of the specialization-constant kernels.
# base.exe (macro era) and new.exe (portable-tuning) from
# E:\odana_tmp\spec, run base, new, base, new, ... so clock and thermal drift
# hit both alike; prints every run's --bench numbers (pp512, tg128,
# pp512@d1024, tg128@d1024 in tok/s) per model.
# usage: powershell -File scratch\bench_spec_ab.ps1 [-Reps 3]
param([int]$Reps = 3)
$dir = "E:\odana_tmp\spec"
$models = @(
  @{ Name = "qwen35-4b"; Path = "E:\odana_tmp\qwen35-4b.gguf"; Extra = @() },
  @{ Name = "inkling-2-mini"; Path = "E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf"; Extra = @("--kv-q8") }
)
function Measure-Exe([string]$exe, $m) {
  $extra = $m.Extra
  $rows = & "$dir\$exe.exe" $m.Path "x" --vulkan --fast --bench @extra 2>$null |
    Select-String -Pattern "^\| (pp|tg)"
  $nums = $rows | ForEach-Object { (($_.Line -split "\|")[2].Trim() -split "\s+")[0] }
  "{0,-15} {1,-5} pp512 {2,8} tg128 {3,7} pp512@d1024 {4,8} tg128@d1024 {5,7}" -f `
    $m.Name, $exe, $nums[0], $nums[1], $nums[2], $nums[3]
}
foreach ($m in $models) {
  for ($r = 1; $r -le $Reps; ++$r) {
    Measure-Exe "base" $m
    Measure-Exe "new" $m
  }
}
