# Standard benchmark of every local model, odana vs llama.cpp, one session
# (RESEARCH 22 protocol): odana --bench --depth 8192 (pp512, tg128 at d0 and
# d8192; Inkling with --kv-q8) and llama-bench -p 512 -n 128 -d 0,8192 -fa 0,1.
# usage: bench_all.ps1 -Odana E:\odana_tmp\srv\bench_vk.exe -Log E:\odana_tmp\bench_all.log
param([string]$Odana, [string]$Log)
$llama = '\\wsl.localhost\ubuntu\home\<user>\claude_zone\llama.cpp-win-vulkan\b12628\llama-bench.exe'
$q4b = '\\wsl.localhost\ubuntu\home\<user>\models\qwen3.5-4b\Qwen3.5-4B-Q4_K_M.gguf'
$models = @(
  @{ name = 'Qwen3.5-4B Q4_K_M'; path = $q4b; extra = @() },
  @{ name = 'Qwen3.5-9B Q4_K_M'; path = 'E:\local-llm\models\qwen3.5-9b\Qwen3.5-9B-Q4_K_M.gguf'; extra = @() },
  @{ name = 'Inkling 2 Mini UD-IQ2_XXS'; path = 'E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf'; extra = @('--kv-q8') },
  @{ name = 'Inkling 2 Mini UD-Q2_K_XL'; path = 'E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-Q2_K_XL.gguf'; extra = @('--kv-q8') }
)
"bench_all $(Get-Date -Format s) odana=$Odana" | Out-File $Log -Encoding utf8
foreach ($m in $models) {
  "=== odana $($m.name)" | Out-File $Log -Append -Encoding utf8
  & $Odana $m.path x --vulkan --fast @($m.extra) --bench --depth 8192 2>&1 |
    Select-String -Pattern 'pp512|tg128|backend|rror' | ForEach-Object { "$_" } | Out-File $Log -Append -Encoding utf8
  "=== llama.cpp $($m.name)" | Out-File $Log -Append -Encoding utf8
  & $llama -m $m.path -p 512 -n 128 -d '0,8192' -fa '0,1' -o md 2>&1 |
    Select-String -Pattern 'pp512|tg128|rror' | ForEach-Object { "$_" } | Out-File $Log -Append -Encoding utf8
}
"done $(Get-Date -Format s)" | Out-File $Log -Append -Encoding utf8
