# Inkling decode speed and MoE kernel profile at ~7.4K depth (ARCHITECTURE
# 5.3.9): 600-token generation without profiling, then 64 profiled tokens.
# usage: moe_speed.ps1 [-Exe E:\odana_tmp\odana_vk_moedec.exe] [-Kv q8|f16]
param([string]$Exe = "E:\odana_tmp\odana_vk_moedec.exe", [string]$Kv = "q8",
      [string]$Model = "E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ2_XXS.gguf")
$prompt = "The quick brown fox jumps over the lazy dog. " * 620
$kvArgs = @()
if ($Kv -eq "q8") { $kvArgs = @("--kv-q8") }
& $Exe $Model $prompt 600 --raw --vulkan --fast @kvArgs 2>&1 | Select-String "tok/s"
& $Exe $Model $prompt 64 --raw --vulkan --fast --profile @kvArgs 2>&1 |
  Select-String "GPU active|moe_|^kernel" | Select-Object -First 6
