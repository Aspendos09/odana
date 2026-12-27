# Diğer açık kaynak kodlama ajanları: keşif ve küçük yerel model uygunluğu (Aralık 2026)

Kapsam: Hermes Agent, OpenCode, Crush, Aider, mini-SWE-agent, pi, Plandex, smolagents, Goose, Qwen Code, Gemini CLI,
Codex CLI, Continue CLI, Cline CLI **dışındaki** ajanlar. Hedef senaryo: Inkling 2 Mini (2-bit), 64K bağlam,
llama.cpp benzeri sunucu (OpenAI `/v1/chat/completions` + native tool calling, Anthropic `/v1/messages`), Windows
host, çalışma alanı WSL Ubuntu; görev "bu ~6.400 satırlık repoda hata var mı?".

İşaretler: [D] = okunan sayfada doğrulandı (WebFetch ile tam sayfa); [U] = yalnızca arama özeti / ikincil kaynak.

## 1. Aday envanteri ve durum (lisans, kurulum, Linux/WSL, CLI/headless)

### Takeaway
Listedeki "büyük isim"lerin bir kısmı 2026'da ölmüş veya donmuş durumda (OpenHands CLI bakımsız, Roo Code kapandı, Kimi
CLI arşivlendi, Refact arşivlendi, Void duraklatıldı). Yaşayan ve terminalden kullanılabilen adaylar: little-coder,
Nanocoder, llama-agent, miniagent, Mistral Vibe, ForgeCode, Kilo CLI, Kimi Code CLI, Trae Agent; Zed ise CLI değil
editör.

### Cited Findings

**little-coder (itayinbarr/little-coder)** — küçük yerel modeller için ayarlanmış terminal ajanı
- [D] Apache-2.0; ~2.8k yıldız, 194 fork; pi ajan çatısının üstüne kurulu; kurulum `npm install -g little-coder` /
  `bun add -g` / curl install.sh, Node.js >= 22.19 gerekli; en son sürüm v1.20.0 olarak anılıyor — [GitHub](https://github.com/itayinbarr/little-coder)
- [D] İşletim sistemi listesi yok; Windows auto-update düzeltmesi geçen bir sorun giderme maddesi Windows'u ima ediyor,
  WSL anılmıyor — [GitHub](https://github.com/itayinbarr/little-coder)
- [D] Repo 11 Nisan 2026'da açılmış, ~78 etiketli sürüm; sürüm tarihi tutarsızlığı var (v1.19.0 vs v1.20.0 "son") — [PromptQuorum review](https://www.promptquorum.com/power-local-llm/little-coder-review)

**Nanocoder (Nano-Collective/nanocoder)** — topluluk yapımı local-first terminal ajanı
- [D] ~2.6k yıldız, 498 fork; `npm install -g @nanocollective/nanocoder`, Homebrew, Nix; headless: `nanocoder run
  --provider ... "görev"`; `review` komutu TTY ister; lisans sayfada adlandırılmamış (LICENSE.md var) — [GitHub](https://github.com/Nano-Collective/nanocoder)
- [U] MCP, subagent, ACP (Zed vb.) desteği — [awesome.ecosyste.ms](https://awesome.ecosyste.ms/projects/github.com%2FNano-Collective%2Fnanocoder)

**llama-agent (gary149/llama-agent)** — llama.cpp'nin içine gömülü ajan
- [D] MIT; llama.cpp fork'u; ~300 yıldız; araçlar bash/read/write/edit/glob/update_plan + MCP; kendi HTTP sunucusu
  `llama-agent-server` (SSE); sürüm etiketi yok, 2026 telif notu, "Gemma 4 Vision" bölümü — [GitHub](https://github.com/gary149/llama-agent)

**miniagent (knapejar/miniagent)** — Windows 11 odaklı, saf Python stdlib terminal ajanı
- [D] MIT; 0 yıldız (çok yeni/az bilinen); `python miniagent.py`, Python 3.8+, paket yok; Windows 11 birincil hedef,
  Win10/Linux/macOS da çalışır (Linux'ta shell aracı bash); WSL anılmıyor — [GitHub](https://github.com/knapejar/miniagent)

**Mistral Vibe CLI** — Mistral'in açık kaynak CLI'ı
- [U] Devstral 2 ile 9 Aralık 2025'te çıktı; CLI Apache-2.0 olarak bildiriliyor (kaynaklar çelişkili, büyük modelin
  lisansıyla karışıyor olabilir) — [Mistral haber](https://mistral.ai/news/devstral-2-vibe-cli), [Analytics Vidhya](https://www.analyticsvidhya.com/blog/2025/12/mistral-devstral-2-and-vibe-cli/)
- [D] Offline/Local sayfası Windows/WSL ve kurulumdan bahsetmiyor; Mac için Vibe Desktop var — [Mistral docs: Local](https://docs.mistral.ai/mistral-vibe/local)

**ForgeCode (antinomyhq / tailcallhq/forgecode)** — Rust terminal ajanı
- [D] Apache-2.0; ~7.6k yıldız, 3.200 commit; `curl -fsSL https://forgecode.dev/cli | sh` veya nix; non-interactive
  `forge -p "..."`, stdin pipe; Windows için `COMSPEC=cmd.exe` ayarı var, açık OS matrisi yok — [GitHub](https://github.com/antinomyhq/forgecode)
- [U] Terminal-Bench 2.0'da Claude Opus 4.6 / GPT-5.4 ile %81.8 (üçüncü taraf); başka sıralamalarda %51.7–58 — [Tensorlake](https://tensorlake.ai/blog/forgecode-terminal-bench), [Terminal Trove](https://terminaltrove.com/compare/ai-coding-agents/forgecode-vs-opencode/)

**Kilo Code / Kilo CLI**
- [U] CLI, MIT lisanslı OpenCode üzerine kurulu; CLI/VS Code/JetBrains istemcileri MIT, Gateway/Cloud kaynak-erişilebilir
  ayrı lisans — [kilo.ai/cli](https://kilo.ai/cli), [VentureBeat](https://venturebeat.com/orchestration/kilo-cli-1-0-brings-open-source-vibe-coding-to-your-terminal-with-support)
- [U] Issue #6871: CLI'da yerel Ollama yerine yalnızca Ollama Cloud seçilebildiği raporu — [GitHub issue](https://github.com/Kilo-Org/kilocode/issues/6871)

**OpenHands CLI (All Hands AI)**
- [D] MIT; `uv tool install openhands --python 3.12` veya install.sh binary; headless `--headless -t "görev"`, `-f
  dosya`, `--json`; **README projenin artık aktif bakımda olmadığını söylüyor, alternatif olarak "Agent Canvas"
  öneriyor** — [README](https://raw.githubusercontent.com/OpenHands/OpenHands-CLI/main/README.md)
- [U] Headless mod her zaman always-approve; `LLM_*` env değişkenleri `--override-with-envs` olmadan yok sayılır — [OpenHands docs: headless](https://docs.openhands.dev/openhands/usage/cli/headless)

**Roo Code**
- [U] Proje kapandı: depo 15 Mayıs 2026'da arşivlendi; `@roo-code/cli` v3.39'da eklendi (headless), bulunan son CLI
  sürümü v0.1.17 pre-release (Mart 2026); halefler: Zoo Code (topluluk fork'u) ve Cline; eski ekip "Roomote" yapıyor — [MorphLLM](https://www.morphllm.com/roo-code), [Kilo karşılaştırma](https://kilo.ai/compare/roo-code-shutdown-roomote), [DeepWiki CLI](https://deepwiki.com/RooCodeInc/Roo-Code/15-cli-application)

**Kimi CLI → Kimi Code CLI (MoonshotAI)**
- [D] `kimi-cli` arşivlendi, salt okunur, "mevcut kurulumlar çalışmayı durduracak"; Apache-2.0; halef Kimi Code CLI — [kimi-cli README](https://raw.githubusercontent.com/MoonshotAI/kimi-cli/HEAD/README.md)
- [D] Kimi Code CLI: MIT; macOS/Linux curl, Windows PowerShell `irm|iex`, Homebrew, npm; Windows'ta Git for Windows
  gerekli (Git Bash kullanır, `KIMI_SHELL_PATH`); yerleşik `coder`/`explore`/`plan` subagent'ları; "diğer uyumlu
  sağlayıcılar" yapılandırılabilir ama README ayrıntı vermiyor — [kimi-code README](https://raw.githubusercontent.com/MoonshotAI/kimi-code/HEAD/README.md)
- [U] Sağlayıcı tipleri `openai_legacy` / `openai_responses` ve `OPENAI_*` env değişkenleri — [Algolia docs index](https://docsearch.algolia.com/mcp/docs/repo/moonshotai/kimi-cli)

**Trae Agent (bytedance/trae-agent)**
- [D] MIT; ~12.2k yıldız, 289 commit, sürüm etiketi yok; Python 3.12+, `uv sync --all-extras` ile kaynaktan kurulum;
  `trae-cli run "..."` (tek görev) ve `trae-cli interactive`; Docker modu; trajectory JSON kaydı; teknik rapor
  arXiv 2507.23370 — [GitHub](https://github.com/bytedance/trae-agent)

**Refact.ai**
- [D] smallcloudai/refact 30 Mayıs 2026'da arşivlendi (BSD-3-Clause, ~3.5k yıldız); geliştirme JegernOUTT/refact
  fork'una taşındı; Refact Cloud emekli; sayfa IDE odaklı, CLI/headless bahsi yok — [GitHub](https://github.com/smallcloudai/refact)

**Void (editör)**
- [U] Geliştirme Ocak 2026'da "geçici olarak duraklatıldı"; Apache-2.0, YC destekli VS Code fork'u; resmi siteden
  doğrulanamadı — [Void review 2026](https://baeseokjae.github.io/posts/void-editor-review-2026/), [OpenAlternative](https://openalternative.co/void)

**Zed Agent**
- [U] Zed dokümanı llama.cpp'yi yerel sağlayıcı olarak listeliyor; sunucudaki modelleri bağlam uzunluğu ve
  tool/vision yetenekleriyle otomatik keşfediyor (yeni llama.cpp sürümü gerekir). Zed bir editör, terminal CLI değil — [Zed docs](https://zed.dev/docs/ai/use-a-local-model.html)

**OpenClaw** (genel amaçlı kişisel ajan, saf kodlama ajanı değil)
- [U] Ollama dokümanı yerel modellerde en az 64K bağlam öneriyor; NVIDIA rehberi en az 32K, mümkünse 64K+ — [Ollama docs](https://docs.ollama.com/integrations/openclaw.md), [NVIDIA](https://build.nvidia.com/spark/openclaw/agent-ready-models)
- [U] OpenClaw'un kendi local-models dokümanı küçük/agresif kuantize modellerin bağlamı kırptığını ve güvenlik
  sızdırdığını uyarıyor — [OpenClaw docs](https://docs.openclaw.ai/gateway/local-models/index.html)

### Inferences
- OpenHands CLI, Roo Code CLI, Kimi CLI (eski), Refact ve Void bu proje için elenmeli: bakımsız/arşiv/duraklatılmış.
- Kimi Code CLI ve OpenClaw büyük model / bulut odaklı; küçük model için tasarım iddiaları yok.

### Gaps
- Nanocoder lisansı sayfada adlandırılmamış; ForgeCode, Nanocoder, Trae Agent için son sürüm tarihleri GitHub
  sayfasında görünmedi.
- codehamr ve giveen/smallcode depoları 404 verdi; doğrulanamadı.
- "Amp benzeri açık alternatif" için ayrı bir aday doğrulanamadı (zaman bütçesi).

## 2. Yerel OpenAI uyumlu uç nokta ve tool-calling modu

### Takeaway
Hemen hepsi OpenAI uyumlu base URL kabul ediyor; native tool calling'e ek olarak **metin tabanlı araç çağrısı onarımı /
alternatif diyalekt** sunanlar (little-coder, miniagent) 2-bit küçük model için en dayanıklı olanlar.

### Cited Findings
- [D] little-coder: `llama-server --jinja`, varsayılan `LLAMACPP_BASE_URL=http://127.0.0.1:8888/v1`,
  `LLAMACPP_API_KEY=noop`; herhangi OpenAI uyumlu sunucu `~/.config/little-coder/models.json` içinde
  `"api": "openai-completions"`; native `tool_calls` + bozuk metin araç çağrılarını (```tool blokları,
  `<tool_call>`, çıplak JSON) onaran ayrıştırıcı — [GitHub](https://github.com/itayinbarr/little-coder)
- [D] miniagent: herhangi OpenAI uyumlu API (llama.cpp, Ollama, vLLM, SGLang); üç diyalekt `spark`, `qwen`, `native`
  (`auto` model adından seçer); `native` yanıt başına 8 araç çağrısına kadar, diğerleri adım başına bir çağrı ve formatı
  prompt'a yazar; llama.cpp sunucusu başlatan `llamacpp` bağlayıcısı — [GitHub](https://github.com/knapejar/miniagent)
- [D] Mistral Vibe: `config.toml`'da `[[providers]]` `api_base`, `api_style = "openai"`, `backend = "generic"`;
  hazır `llamacpp` sağlayıcı ön ayarı `http://127.0.0.1:8080/v1`; `max_context_length` sunucuya göre ayarlanmalı;
  sunucu akışta token kullanımını bildirmeli (`stream_options.include_usage`); vLLM için `--tool-call-parser mistral
  --enable-auto-tool-choice` — [Mistral docs: Local](https://docs.mistral.ai/mistral-vibe/local)
- [D] ForgeCode: `.env` içinde `OPENAI_API_KEY` + `OPENAI_URL`, model `forge.yaml`'da, ya da `forge provider login`
  ile OpenAI-compatible seçeneği; `max_tool_failure_per_turn`, `FORGE_TOOL_TIMEOUT` — [GitHub](https://github.com/antinomyhq/forgecode)
- [U] ForgeCode FAQ: yerel model OpenAI uyumlu API sunucusuyla kullanılabilir; GPT-OSS-20B/120B ile deneyim yazısı — [FAQ](https://www.mintlify.com/antinomyhq/forge/resources/faq), [dev.to](https://dev.to/forgecode/forgecode-x-openais-open-model-our-first-impression-with-openais-gpt-oss-models-48d2)
- [D] Trae Agent: YAML'da sağlayıcı altında `base_url`; Ollama `--provider ollama --model qwen3` — [GitHub](https://github.com/bytedance/trae-agent)
- [D] OpenHands: model `openai/<model-id>`, Base URL `http://host.docker.internal:<port>/v1`; dokümanda llama.cpp ve
  native/mock function calling ayrımı yok — [OpenHands local LLMs](https://docs.openhands.dev/openhands/usage/llms/local-llms)
- [D] llama-agent: OpenAI uyumluluğu anılmıyor; doğrudan llama.cpp motoru içinde çalışıyor, kendi sunucusu var — [GitHub](https://github.com/gary149/llama-agent)
- [U] Nanocoder: yerel modeller OpenAI uyumlu base URL ile (Ollama :11434, llama.cpp :8080) — [Nanocoder docs index](https://docsearch.algolia.com/mcp/docs/repo/nano-collective/nanocoder)
- [U] Kilo: LM Studio'nun OpenAI uyumlu sunucusuna yönlendirme; `~/.config/kilo/kilo.json` — [kilo.ai/local-models](https://kilo.ai/local-models), [GMI docs](https://docs.gmicloud.ai/coding-tools/kilo)

### Inferences
- odana sunucusu `--jinja` eşdeğeri native tool calling ve akışta `usage` verdiği sürece Vibe, little-coder, miniagent,
  ForgeCode, Trae Agent, Nanocoder doğrudan bağlanabilir. Vibe özellikle `stream_options.include_usage` ister — odana
  sunucusunda bu yoksa Vibe testi öncesi eklenmeli.
- Hiçbiri Anthropic `/v1/messages` gerektirmiyor; hepsi OpenAI yolunu kullanır.
- llama-agent ayrı bir llama.cpp fork'u olduğu için odana sunucusuyla doğrudan kullanılamaz; yalnızca tasarım fikri
  kaynağı olarak değerli.

### Gaps
- Trae Agent, Kimi Code ve Nanocoder'ın native tool calling başarısız olursa metin fallback'i olup olmadığı doğrulanamadı.

## 3. Prompt/araç yükü, bağlam yönetimi, kabuk yürütme

### Takeaway
Bağlam yönetimini en ayrıntılı ve küçük modele göre yapan iki aday little-coder (%80'de compaction, 30 satırlık okuma
kırpması, read-before-edit) ve miniagent (%70'te kademeli kırpma, sabitlenmiş plan, bitmiş plan adımlarının geçmişini
atma). ForgeCode'da otomatik compaction yok.

### Cited Findings
- [D] little-coder: temel pi ~1000 token sistem prompt'u ve 4 araç; little-coder ~30 eklenti + 30 skill dosyası ekliyor,
  soğuk başlangıç ~7k token; skill kartları yalnız gereken turda enjekte; büyük okumalar 30 satıra kırpılıp arama
  öneriliyor; write mevcut dosyanın üzerine yazmayı reddediyor; düşünme-token bütçesi, döngü/halüsinasyon tespiti, tur
  sınırı; %80 bağlamda compaction (ayarlanabilir) + compaction döngü koruması; Plan Mode, salt-okur `dispatch`
  alt-ajanları (varsayılan seri — tek model sunucusunda çekişmeyi önlemek için), `ShellStart` arka plan işleri,
  evidence store araçları — [GitHub](https://github.com/itayinbarr/little-coder), [PromptQuorum](https://www.promptquorum.com/power-local-llm/little-coder-review)
- [D] miniagent: araçlar ask/browse/edit/grep/plan/read/sh/websearch/write; varsayılan pencere 65.536, %70'te kırpma:
  önce eski reasoning, bayat dosya okumaları ve uzun araç çıktısı yerinde küçültülür, yetmezse konuşmanın ortası
  kesilir; sistem prompt'u, asıl görev ve plan korunur; bitmiş plan maddesinin çalışma geçmişi atılır (%30 checkpoint);
  `read` en çok 4 dosya, kesilen çıktının sonunda gösterilmeyen kısmın taslağı; `memory/INDEX.md` proje notları
  (görev başına bir ek model çağrısı, `--no-memory`); tekrarlanan başarısız çağrılar engellenir; boş/kesik yanıt
  "bitti" sayılmaz — [GitHub](https://github.com/knapejar/miniagent)
- [D] llama-agent: prompt token'ları ~%75'i geçince eski mesajlar modelle özetlenip değiştiriliyor, taşmada otomatik
  yeniden deneme; varsayılan açık — [GitHub](https://github.com/gary149/llama-agent)
- [D] ForgeCode: compaction yalnızca manuel (`:compact`); `max_requests_per_turn`; ajanlar `forge` (yazar), `sage`
  (salt okur araştırma), `muse` (plan → `plans/`) — [GitHub](https://github.com/antinomyhq/forgecode)
- [U] ForgeCode'da oturumlar arası kalıcı hafıza ve checkpoint/resume yok — [Tensorlake](https://tensorlake.ai/blog/forgecode-terminal-bench)
- [D] Trae Agent: araçlar `bash`, `str_replace_based_edit_tool`, `sequentialthinking`, `task_done`; `max_steps`
  (örn. 200); bağlam yönetimi belgelenmemiş; Lakeview adım özetleri — [GitHub](https://github.com/bytedance/trae-agent)
- [D] OpenHands: Ollama varsayılan 4096 bağlamda "sistem prompt'u bile sığmaz"; en az ~22K, tercihen 32K; condenser
  yapılandırması `agent_settings.json`'da — [OpenHands local LLMs](https://docs.openhands.dev/openhands/usage/llms/local-llms), [README](https://raw.githubusercontent.com/OpenHands/OpenHands-CLI/main/README.md)
- [D] Kimi Code CLI: Windows'ta kabuk olarak Git Bash — [README](https://raw.githubusercontent.com/MoonshotAI/kimi-code/HEAD/README.md)
- [D] ForgeCode: kabuk `SHELL=/bin/zsh` (Unix) / `COMSPEC=cmd.exe` (Windows) — [GitHub](https://github.com/antinomyhq/forgecode)

### Inferences
- WSL çalışma alanı için: ajanı WSL içinde çalıştırmak (Linux bash) ve sunucuya Windows host IP'si üzerinden bağlanmak,
  Windows kabuğuyla (cmd/Git Bash) WSL yollarını karıştırmaktan daha az sorunlu görünüyor. miniagent Windows-yerel
  olsa da Linux'ta bash kullandığı için WSL içinde de çalışmalı (doğrulanmadı).
- 6.400 satırlık repo ~60–80K token eder; 64K pencereye tümü sığmaz. Okuma kırpması + compaction + plan sabitleme
  (little-coder, miniagent) olmadan "hata var mı" taraması pencereyi taşırır.
- OpenHands'in ~22K minimum önerisi, sistem prompt'unun büyük olduğuna işaret ediyor (doğrudan ölçüm yok).

### Gaps
- Vibe, Trae, Kimi Code, Nanocoder, ForgeCode için ölçülmüş sistem prompt + araç şeması token sayısı bulunamadı.

## 4. Olgunluk ve küçük/kuantize modelle kanıt

### Takeaway
Küçük modelle **sayısal** kanıt yalnızca little-coder'da var (Qwen3.5-9B Q4_K_M ile Terminal-Bench 2.0 %9.2; Aider
Polyglot'ta vanilla Aider'ın %19.11'ine karşı %45.56). Diğerlerinin küçük model kanıtı yok ya da yalnız iddia düzeyinde.

### Cited Findings
- [D] little-coder (kendi raporu): Aider Polyglot Qwen3.5-9B (Ollama) %45.56 vs eşleşmiş vanilla Aider %19.11;
  Qwen3.6-35B-A3B %78.67; Terminal-Bench-Core v0.1.1 %40.0 (35B-A3B); Terminal-Bench 2.0 %24.6 ± 3.2 (35B-A3B, sıra
  120) ve %9.2 ± 2.4 (Qwen3.5-9B Q4_K_M, sıra 142); GAIA %40; donanım i9-14900HX, 32 GB RAM, 8 GB VRAM — [GitHub](https://github.com/itayinbarr/little-coder)
- [D] PromptQuorum: little-coder sonuçları öz-bildirim, bağımsız denetlenmemiş — [PromptQuorum](https://www.promptquorum.com/power-local-llm/little-coder-review)
- [D] miniagent yalnızca Spark-X2.5-4B için ayarlanmış/test edilmiş; bench betiği var ama sonuç yok — [GitHub](https://github.com/knapejar/miniagent)
- [D] llama-agent: Gemma 4 E4B (~5 GB kuantize) ile 8 GB dizüstünde çalıştırma vurgusu; benchmark yok — [GitHub](https://github.com/gary149/llama-agent)
- [D] OpenHands: önerilen ilk yerel model Qwen3.6-35B-A3B, ≥24 GB VRAM; topluluk raporu qwen2.5-coder-14b ile
  çalışıyor; "bazı yerel modeller güvenilir araç kullanımında zorlanabilir" — [OpenHands local LLMs](https://docs.openhands.dev/openhands/usage/llms/local-llms)
- [D] Mistral Vibe: yerel için en küçük önerilen Devstral Small 2 (24B); 4-bit + 32K bağlam için 24 GB VRAM — [Mistral docs: Local](https://docs.mistral.ai/mistral-vibe/local)
- [D] Kilo: 8 GB'da 7–9B Q4; Falcon H1R 7B güvenilir otonom ajan olmaz; küçük modeller en çok açıklama, commit mesajı,
  odaklı düzenleme için güvenilir — [kilo.ai/local-models](https://kilo.ai/local-models)
- [U] Genel: ~7–8B modeller temel araç çağrılarını yapar, karmaşık görevler daha büyük model ister — [llama.cpp discussion #14758](https://github.com/ggml-org/llama.cpp/discussions/14758)
- [U] Küçük modeller araç çağrısında sık başarısız; en az 64K bağlam ve araç-eğitimli model önerisi — [diylabhub](https://diylabhub.com/opencode-local-model-ollama-coding-agent-guide/)
- Yıldızlar [D]: Trae Agent ~12.2k, ForgeCode ~7.6k, Refact ~3.5k (arşiv), little-coder ~2.8k, Nanocoder ~2.6k,
  llama-agent ~300, miniagent 0 — kaynaklar yukarıdaki GitHub sayfaları.

### Inferences
- 2-bit küçük bir modelin Terminal-Bench tarzı genel görevlerde düşük kalması beklenir (9B Q4 ile %9.2); "hata var mı"
  gibi salt okuma ağırlıklı görev daha kolay olsa da ajan seçiminden çok okuma stratejisi belirleyici olacak.
- Trae Agent ve ForgeCode'un yüksek skorları sınır modellerle; küçük model kanıtı değildir.

### Gaps
- Bu ajanların hiçbiri için 2-bit kuantize ~4B sınıfı modelle bağımsız ölçüm bulunamadı.
- r/LocalLLaMA başlıkları aramada çıkmadı; topluluk konsensüsü doğrulanamadı.

## 5. Küçük model / küçük bağlam için açıkça tasarlananlar ve tasarım tercihleri

### Takeaway
Açıkça küçük model için tasarlananlar: **little-coder**, **miniagent**, **llama-agent**, **Nanocoder** (model boyutuna
göre araç seti). Ortak desen: az araç, kısa prompt, okumayı kırp, plan/notu bağlam dışında ya da sabitlenmiş tut,
eşik tabanlı compaction, araç çağrısı onarımı, döngü tespiti. Repo haritası (Aider tarzı) bu adayların hiçbirinde ana
özellik değil.

### Cited Findings
- [D] little-coder: koşullu skill kartları (yalnızca gerektiğinde), read-before-edit, 30 satır okuma kırpması, plan →
  `.pi/approved-plan.md` → `/implement`, seri alt-ajanlar, faz başına model seçimi (`/plan-model`, `/action-model`),
  büyük/bulut model seçilince küçük-model eklentileri otomatik kapanır, düşünme bütçesi, çıktı onarımı — [GitHub](https://github.com/itayinbarr/little-coder), [PromptQuorum](https://www.promptquorum.com/power-local-llm/little-coder-review)
- [D] miniagent: tam-dize `edit` ("küçük model için en basit güvenilir yama"), araç başına JSON kurtarma ipuçları,
  sabitlenmiş plan kontrol listesi, kademeli kırpma, `memory/INDEX.md` yapılandırılmış notlar, varsayılan düşük
  reasoning effort — [GitHub](https://github.com/knapejar/miniagent)
- [D] llama-agent: "küçük yerel modeller için optimize edilmiş, bir basit döngü ve birkaç yerleşik araç"; %75'te
  özetleme — [GitHub](https://github.com/gary149/llama-agent)
- [U] Nanocoder: auto modda ≤15B modellere "minimal", ≤4B modellere "nano" araç seti; bağlam küçükse modelin önceki
  eylemleri unutup sonsuz tekrara girebileceği uyarısı; ekip küçük yerel modelleri etkin kılmayı hedefliyor — [Nanocoder docs index](https://docsearch.algolia.com/mcp/docs/repo/nano-collective/nanocoder), [GitHub](https://github.com/Nano-Collective/nanocoder)
- [U] Aider'ın kompakt repo haritası ve search/replace formatı pencerenin çoğunu koda bırakır (8–16K "çalışılabilir") — [llmconfigurator](https://llmconfigurator.com/en/guides/coding-agents/terminal-coding-agents-local-models)
- [U] codehamr: minimal local-first terminal ajanı, varsayılan 32K, ~30B sınıfı model öneriyor (repo fetch 404) — [arama sonucu: github.com/codehamr/codehamr](https://github.com/codehamr/codehamr)

### Inferences
- Bizim senaryo için deneme sırası önerisi: (1) little-coder — küçük model kanıtı ve en zengin bağlam disiplini, pi
  tabanlı (pi'yi inceleyen araştırmacıyla örtüşür); (2) miniagent — 64K varsayılanı, sabit plan + kademeli kırpma tam
  bizim pencereye uyuyor, Windows-yerel, bağımlılıksız; ama 0 yıldız, tek model test edilmiş; (3) Nanocoder — "nano"
  araç profili ≤4B için; (4) Mistral Vibe — bakımlı ve resmi `llamacpp` ön ayarı var ama 24B+ için tasarlanmış.
- Trae Agent, ForgeCode, Kimi Code, Kilo CLI: çalışır ama küçük model için özel tasarım yok; ikinci planda.
- Ajan seçiminden bağımsız olarak odana tarafında "per-file review loop" (dosya dosya oku-not al-özetle) gibi bir yapı
  ya plan dosyası (little-coder) ya da `memory/INDEX.md` (miniagent) üzerinden kurulabilir.

### Gaps
- Inkling 2 Mini ile herhangi bir ajanın doğrudan denemesi yok; tüm uygunluk yargıları belgeye dayalı.
- Nanocoder araç profili eşikleri yalnızca docs index özetinden; ana sayfada doğrulanmadı.
- "Amp benzeri", "8B/14B/30B local agent" aramalarında yukarıdakiler dışında doğrulanmış yeni aday çıkmadı.
