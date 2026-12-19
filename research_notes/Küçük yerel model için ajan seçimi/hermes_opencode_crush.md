# Hermes Agent, OpenCode ve Crush: küçük yerel modelle (Inkling 2 Mini, 2-bit, 64K) ajan olarak uygunluk

Tarih: 2026-12-11. İşaretler: [D] = okunan sayfada doğrulandı; [U] = ikincil kaynak, ayna site veya doğrulanmamış.
Not: Bazı sayfalar özetleyici bir fetch aracıyla okundu; sayılar o özetten geliyor. Kesin karar öncesinde kritik sayılar (özellikle eşikler) kaynak kodda yeniden kontrol edilmeli.

## 1. Lisans, kurulum, Linux/WSL desteği

### Takeaway
Üçü de Linux/WSL'de kolayca kuruluyor. Hermes ve OpenCode MIT lisanslı. Crush FSL-1.1-MIT lisanslı: kaynağı açık ama ilk iki yıl rakip ticari kullanımı kısıtlıyor; kişisel değerlendirme için sorun değil.

### Cited Findings
- **Hermes**: MIT [D]; kurulum Linux/macOS/WSL2 için shell betiği, native Windows için PowerShell betiği, Termux için APT [D]; "Native Windows is fully supported" [D]; ~270.7k yıldız, 5k+ açık issue ve 5k+ açık PR [D] — [GitHub](https://github.com/NousResearch/hermes-agent)
- **Hermes** sürümleri: v1.0.0 8 Aralık, v1.0.1 ve v1.0.2 10–11 Aralık 2026; neredeyse her gün canary sürüm çıkıyor [D]; v1.0.1'de "llama.cpp engines are now installed on demand" (masaüstü paketi için) [D] — [Releases](https://github.com/NousResearch/hermes-agent/releases)
- **OpenCode**: repo artık `anomalyco/opencode`; MIT [D]; ~232.5k yıldız, ~3k açık issue, ~1.4k açık PR [D]; kurulum: `curl -fsSL https://opencode.ai/v2/install | bash` ($HOME/.opencode/bin'e kurar), `npm i -g @opencode/cli@latest`, brew, pacman/AUR, mise, nix [D]; Windows'ta yalnızca masaüstü uygulaması listelenmiş, Linux CLI'ı tam [D] — [GitHub](https://github.com/anomalyco/opencode)
- **OpenCode** sürümleri: v2.5.1 9 Aralık 2026'da "Latest"; ayrıca `opencode-native 0.1.0-preview.4–6` (9–11 Aralık) ön sürümleri var [D] — [Releases](https://github.com/anomalyco/opencode/releases)
- **OpenCode V2 bir kırılma noktası**: dokümanlar legacy `tools`, `permission`, `maxSteps` ve `prompt` alanlarını yeni V2 yapılandırmasında kullanmamayı söylüyor [D] — [Agents](https://opencode.ai/docs/agents/). 2026 öncesi bloglar (v1.x) eski şemayı anlatıyor.
- **Crush**: FSL-1.1-MIT [D]; kurulum Homebrew, npm (`@charmland/crush`), AUR, Winget, Scoop, FreeBSD pkg, `go install`, Debian/Ubuntu, Fedora, Nix ve doğrudan binary [D]; macOS, Linux, Windows (PowerShell ve WSL), Android ve BSD'ler [D]; ~29.4k yıldız, 301 açık issue, 304 açık PR [D] — [GitHub](https://github.com/charmbracelet/crush)
- **Crush** sürümleri: v1.0.0 10 Aralık; v0.105.0 3 Aralık; v0.104.0 27 Kasım; v0.103.0 26 Kasım. Yaklaşık haftada bir sürüm çıkıyor [D] — [Releases](https://github.com/charmbracelet/crush/releases)

### Inferences
- Üçü de hızlı değişiyor; OpenCode V2, Hermes v1.0 ve Crush v1.0 son 1–2 haftada çıktı. Değerlendirmede sürüm sabitlenmeli.
- Crush tek Go binary'si olduğu için en hafif kurulum o. OpenCode'un npm/Bun tabanı ve Hermes'in Python tabanı daha ağır, ancak bu ayak izi ölçülmedi.

### Gaps
- Kurulu disk boyutu ve RAM ayak izi için yayımlanmış ölçüm bulunamadı.

## 2. Yerel OpenAI-uyumlu uç nokta, model adı, bağlam ayarı, tool-calling modu

### Takeaway
Üçü de özel `base_url`, keyfi model adı ve elle bağlam penceresi ayarını destekliyor. Hermes ve Crush ayrıca Anthropic `/v1/messages` taşımasını açıkça sunuyor. Tool çağrısı üçünde de native function calling (OpenAI `tools`). Metin/XML ayrıştırması yok, bu yüzden sunucunun tool-call ayrıştırması (llama.cpp'de `--jinja`) doğru çalışmalı.

### Cited Findings
- **Hermes** config anahtarları: `model.provider: custom`, `model.base_url` (örnek `http://localhost:8000/v1`), `model.default`, `api_key` veya `key_env`, isteğe bağlı `context_length`; `/v1/chat/completions` sunan her sunucuyla çalışıyor [D] — [Providers](https://hermesagent.com/docs/integrations/providers)
- **Hermes kritik koşulu**: araçlı ajan kullanımı için en az **64,000 token** bağlam istiyor, daha küçük pencere başlangıçta reddediliyor [D] — [Providers](https://hermesagent.com/docs/integrations/providers). Hedef 64K tam sınırda: `context_length` 64000 veya üstü olmalı (65536 güvenli).
- **Hermes taşıma seçimi**: `providers:` altında `transport: chat_completions | anthropic_messages | codex_responses`; boş bırakılırsa URL'den tahmin ediliyor (`/anthropic` yolu `anthropic_messages` olur) [D] — [Providers](https://hermesagent.com/docs/integrations/providers)
- **Hermes / llama.cpp**: `--jinja` gerekli; yoksa sunucu "ignores the `tools` parameter entirely" [D]. `-np` paralel slotları bağlamı bölüyor (`-c 64000 -np 4` slot başına ~16k bırakıyor) [D]. WSL2 NAT modunda sunucu localhost dışına bağlanmalı (`--host 0.0.0.0`) [D] — [Providers](https://hermesagent.com/docs/integrations/providers)
- **Hermes** bağlam uzunluğunu yanlış otomatik algılayabiliyor; `model.context_length` açıkça verilmeli ve başlangıç satırından veya `/usage` ile kontrol edilmeli [D] — [Troubleshooting](https://hermesagent.com/docs/guides/troubleshooting-agent-quality)
- **OpenCode V2**: OpenAI-uyumlu runtime'lar için `package: "@opencode/ai/providers/openai-compatible"`, `settings.baseURL` ve açık bir `models` haritası kullanılıyor. Her model `limit.context`, `limit.output` ve `capabilities` (tool desteği dahil) alabiliyor [D]. Ollama, LM Studio ve vLLM otomatik keşfediliyor; vLLM modelleri "start with tools disabled" [D] — [Providers](https://opencode.ai/docs/providers/)
- **OpenCode**: model için limit yoksa otomatik sıkıştırma da yok. Pencere `limit.input`, en fazla `limit.context` [D] — [Compaction](https://opencode.ai/v2/docs/compaction). Yani yerel modelde `limit.context` mutlaka verilmeli.
- **Crush** sağlayıcı tipleri: `completions`, `responses`, `messages` ve yerel `ollama`, `lmstudio`, `llamacpp`; eski `openai`, `openai-compat`, `anthropic` otomatik taşınıyor. Model başına `--context-window N` ve `--default-max-tokens N` ayarlanabiliyor [D] — [crush-config SKILL.md (resmi repo)](https://raw.githubusercontent.com/charmbracelet/crush/main/internal/skills/builtin/crush-config/SKILL.md)
- **Crush** v0.80.0 llama.cpp, oMLX, LM Studio, LiteLLM ve Ollama uç noktaları için bağlam penceresini otomatik algılıyor; daha önce pencereyi sıfıra ayarlıyordu [U] — [newreleases v0.80.0](https://newreleases.io/project/github/charmbracelet/crush/release/v0.80.0)
- **Crush** v0.102.0: tool çağıramayan Ollama modelleri model listesinde gizleniyor [D] — [Releases](https://github.com/charmbracelet/crush/releases)
- Genel llama.cpp uyarısı: KV cache kuantizasyonu (`-ctk q4_0`) tool-calling başarımını düşürebiliyor [U]. Stok OpenCode, modelin tool çağrısını düz JSON metni olarak döndürdüğü durumda toparlanamıyor [U] — [gist](https://gist.github.com/daniel-farina/87dc1c394b94e45bb700d27e9ea03193)

### Inferences
- Odana sunucusu OpenAI tool-call formatını doğru üretmeli. Üç ajanın hiçbiri metin içindeki tool çağrılarını kurtarmıyor; bu, Inkling 2-bit için en riskli nokta.
- Hermes'in 64K tabanı hedef pencereyle tam örtüşüyor. Sistem istemi ve şemalar büyük olduğu için kullanılabilir pay en küçük ajan Hermes.

### Gaps
- Inkling 2 Mini için bu ajanlarla yayımlanmış bir deneyim bulunamadı.
- OpenCode V2'nin Anthropic `/v1/messages` sağlayıcısını özel `baseURL` ile nasıl kurduğu sayfada görülmedi (sağlayıcı paketleri var ama örnek okunmadı).

## 3. Sistem istemi ve tool şemalarının token boyutu; tool sayısı ve kapatma/tembel yükleme

### Takeaway
Ölçülmüş tek net sayı OpenCode v1.18 için var: ilk tur ~7.5K token. Hermes için bayt cinsinden ölçüm var: ~30 KB istem ve ~48 KB şema (37 tool). Bu yaklaşık 18–20K token eder, ama bu bir tahmin. Crush için sayı bulunamadı. Üçünde de tool kapatılabiliyor. Hermes'te ayrıca Tool Search ile tembel şema yükleme var.

### Cited Findings
- **OpenCode 1.18.31 ölçümü** (llama-server usage alanı): ilk build-agent turu 10 tool ile **7,516 prompt token**; sistem istemi 9,733 karakter; tool tanımları ~21,144 karakter JSON ve bunun 5,310'u yalnızca `bash`. `webfetch`, `task`, `todowrite` ve `skill` reddedilince 6 tool ile **5,335 token** (~%29 az). Başlık isteği ayrıca 558 token. Testteki tepe bağlam 8,932 token [U: üçüncü taraf blog, ama ölçüm ayrıntılı] — [jacar.es](https://jacar.es/en/opencode-with-local-models/)
- **OpenCode V2** yerleşik tool'ları: `read`, `glob`, `grep`, `edit`, `write`, `patch` (yalnız GPT), `shell`, `webfetch`, `websearch`, `generate_image`, `question`, `skill`, `subagent`, `execute` (Code Mode), oturum ve worktree araçları, `browser` [D]. MCP tool'ları varsayılan olarak `execute` (Code Mode) arkasında namespace içinde duruyor; `execute` reddedilirse tam tanımlar her istekte gönderiliyor [D] — [Tools](https://opencode.ai/docs/tools/)
- **OpenCode V2** tool kapatma: `permissions` listesinde `{action, resource, effect: allow|ask|deny}`; eylemler `shell`, `edit`, `subagent`, `read`, `glob`, `grep`, `webfetch`, `websearch`, `skill`... [D] — [Agents](https://opencode.ai/docs/agents/)
- **OpenCode**: model başına "tool tanımlarını gönderme" bayrağı için açılmış bir issue var; v1.0.25'te uygulanmadığı ve sessizce yok sayıldığı söyleniyor [U] — [issue #4255](https://github.com/anomalyco/opencode/issues/4255)
- **Hermes ölçümü** (issue #34667, 29 Mayıs 2026): sistem istemi 26,236 karakter / 30,638 B. Bunun 14.6 KB'ı `<available_skills>` indeksi, 3.4 KB MEMORY, 2.6 KB USER PROFILE, ~2.5 KB çift kopyalanmış çıktı biçimi rehberi. **37 tool şeması 48,948 B JSON** [D]. Issue `hermes prompt-size` teşhis komutunu ekleyen PR #35276 ile kapandı; kompakt skill indeksi uygulandığı görülmedi [D] — [issue #34667](https://github.com/NousResearch/hermes-agent/issues/34667)
- **Hermes**: README "40+ tools" diyor [D] — [GitHub](https://github.com/NousResearch/hermes-agent). Toolset'ler: `web`, `search`, `terminal`, `file`, `browser`, `vision`, `image_gen`, `skills`, `tts`, `todo`, `memory`, `session_search`, `cronjob`, `code_execution`, `delegation`, `clarify`, `messaging`, `debugging`, `safe` vb.; seçim `hermes chat --toolsets "web,terminal"` ile yapılıyor [D] — [Tools](https://hermesagent.com/docs/user-guide/features/tools)
- **Hermes** küçültme yolları: `hermes chat -t "terminal"`, oturum içinde `/tools disable`, ölçüm için `/context` ve `/context all` [D] — [Troubleshooting](https://hermesagent.com/docs/guides/troubleshooting-agent-quality). `--ignore-rules` AGENTS.md, SOUL.md, memory ve önyüklü skill enjeksiyonunu atlıyor [D] — [CLI](https://hermesagent.com/docs/reference/cli-commands)
- **Hermes Tool Search**: MCP ve çekirdek dışı plugin tool'larının yerine 3 köprü tool koyuyor (`tool_search`, `tool_describe`, `tool_call`). Varsayılan `enabled: auto` (şu an `on` gibi davranıyor). Listeleme bütçesi bağlamın `threshold_pct` 5%'i ile `listing_max_tokens` 4000'den küçük olanı. Çekirdek built-in'ler eager kalıyor; soğuk built-in'ler `tools.tool_search.defer` ile ertelenebiliyor. Bedeli: ilk kullanımda 1–2 ek model çağrısı ve modelin iyi arama sorgusu yazması gerekiyor [D] — [Tool Search](https://hermesagent.com/docs/user-guide/features/tool-search)
- **Hermes** için üçüncü taraf "tool slimmer" eklentisi tool şemalarını kırpıyor [U] — [docs/plugins/tool-slimmer](https://hermes-agent.nousresearch.com/docs/plugins/tool-slimmer)
- **Crush**: `options.disabled_tools` (örnek `["bash","sourcegraph"]`); reddedilen tool ajandan tamamen gizleniyor; MCP sunucuları da kendi `disabled_tools` listesini alıyor [D] — [crush-config SKILL.md](https://raw.githubusercontent.com/charmbracelet/crush/main/internal/skills/builtin/crush-config/SKILL.md). `option subagents false` ile subagent kapatılabiliyor [D] — aynı kaynak.

### Inferences
- Hermes'te 48 KB şema + 30 KB istem ≈ 78 KB ≈ ~18–20K token (4 B/token varsayımıyla tahmin). Bu, 64K'nın ~%30'u. `-t terminal,file` ve `--ignore-rules` ile ciddi küçülme beklenir; doğrulamak için `/context all` ölçülmeli.
- OpenCode ~5–7.5K ile 64K'nın ~%10'unu kullanıyor. V2 tool listesi v1.18'den farklı (`execute`, `browser`, `subagent`), bu yüzden V2 sayısı yeniden ölçülmeli.
- Kendi ölçüm yöntemimiz: her ajanı Odana sunucusuna bağlayıp ilk isteğin `prompt_tokens` değerini kaydetmek.

### Gaps
- Crush'ın sistem istemi ve şema boyutu için ölçülmüş sayı bulunamadı. Tam yerleşik tool listesi de resmi kaynakta okunamadı (örneklerde `view`, `ls`, `grep`, `edit`, `bash`, `sourcegraph` geçiyor).
- OpenCode V2 için ölçülmüş token sayısı yok.

## 4. Bağlam yönetimi: sıkıştırma, tool çıktısı budama, okuma sınırları, döngü korumaları, subagent, notlar, kural dosyaları

### Takeaway
Bu konuda en olgun ajan Hermes: %50'de sıkıştırma (pencere 512K altındaysa taban %75), LLM'siz tool çıktısı budama, okuma tekrarını kesen döngü koruması ve kalıcı hafıza. OpenCode V2'de özet tabanlı sıkıştırma var (15% tampon / 15K tutma) ve okuma 2000 satırla sınırlı. Crush v1.0.0 %60'ta tool çıktısı budama ve %80'de özetleme getirdi. Üçünde de subagent var ama küçük modelin onu çağırmayı seçmesi gerekiyor.

### Cited Findings
**Hermes**
- Sıkıştırma `compression.threshold: 0.50` varsayılan, "Below 512K windows, the trigger is floored at 75%". 64K pencerede tetik bu yüzden ~%75 ≈ 48K olur (çıkarım). Gateway güvenlik ağı sabit %85 [D] — [Context compression](https://hermesagent.com/docs/developer-guide/context-compression-and-caching). Not: başka aynalar farklı varsayılanlar veriyor (DeepWiki 0.75) [U] — [DeepWiki](https://deepwiki.com/NousResearch/hermes-agent/10.1-context-compression)
- Faz 1 (LLM'siz): korunan kuyruğun dışında kalan ve 200 karakterden uzun tool sonuçları "[Old tool output cleared to save context space]" ile değiştiriliyor; ham hali `cache/pruned/` altına arşivleniyor [D]. `tail_mode: lean` kuyruğu pencerenin %2.5'i (10K taban, 25K tavan); `protect_last_n: 20`; `protect_first_n: 3` [D] — aynı kaynak
- Özet modeli `auxiliary.compression` (varsayılan otomatik). Özet modelinin penceresi ana modelinkinden küçükse özet başarısız olur ve orta turlar özetsiz düşer. Özet bütçesi en fazla `min(context_length×0.05, 12000)` [D] — aynı kaynak
- Okuma ve arama döngü koruması (PR #705, 10 Mart 2026'da birleştirildi): aynı dosyanın ardışık 3. okumasında uyarı veriyor, 4. ve sonrasında engelliyor; aynı `search_files` çağrısı için de geçerli; araya giren başka bir tool sayacı sıfırlıyor; farklı offset'ler tetiklemiyor. Sıkıştırma sonrası "okunan dosyalar, tekrar okuma" mesajı ve yalnız bekleyen todo'ları yeniden enjekte ediyor [D] — [PR #705](https://github.com/NousResearch/hermes-agent/pull/705)
- `read_file` 10 MB üstü ve ikili dosyaları reddediyor; sayfada satır limiti verilmiyor [D] — [Tools](https://hermesagent.com/docs/user-guide/features/tools)
- Hafıza: MEMORY.md 2,200 karakter (~800 token), USER.md 1,375 karakter (~500 token) ile sınırlı [D] — [Troubleshooting](https://hermesagent.com/docs/guides/troubleshooting-agent-quality). FTS5 oturum araması var [D] — [GitHub](https://github.com/NousResearch/hermes-agent)
- Subagent: izole subagent'lar (`delegation` toolset'i) [D] — [GitHub](https://github.com/NousResearch/hermes-agent), [Tools](https://hermesagent.com/docs/user-guide/features/tools). Kural dosyaları AGENTS.md, SOUL.md ve .cursorrules otomatik enjekte ediliyor (`--ignore-rules` ile kapanıyor) [D] — [CLI](https://hermesagent.com/docs/reference/cli-commands)
- Sıkıştırma sistem istemini küçültmüyor, yalnız konuşmayı sıkıştırıyor [U] — [computingforgeeks](https://computingforgeeks.com/hermes-agent-local-model-cpu/)

**OpenCode V2**
- Otomatik sıkıştırma `compaction.auto: true`. Tetik "window minus buffer": `compaction.buffer` varsayılan "15%" ama **en az 16k**. Son ~`compaction.keep.tokens: 15000` token özetin yanında tutuluyor. `compaction.background: true` özeti önceden hazırlıyor. Sağlayıcı "çok uzun" hatası dönerse bir kez sıkıştırıp yeniden deniyor [D] — [Compaction](https://opencode.ai/v2/docs/compaction)
- V2 eski tool çıktılarını yerinde budamıyor. V1'de prune vardı; V2 eski konuşmayı özetle değiştiriyor. Tutulan kısımda uzun tool çıktısı kısaltılıyor [D] — aynı kaynak
- V1 prune (tarihsel): PRUNE_PROTECT = 40,000 ve PRUNE_MINIMUM = 20,000 token; `"compaction": {"prune": false}` veya `OPENCODE_DISABLE_PRUNE` ile kapanıyordu [U] — [gist](https://gist.github.com/sam-saffron-jarvis/2c8a6c26297f5748dac55b597381d268)
- `read`: sayfa başına 2,000 satır ve 50 KiB; 2,000 karakterden uzun satırlar kısaltılıyor. `grep` varsayılan 100 eşleşen satır. Büyük `shell` çıktısı kısaltılıp tamamı dosyada saklanıyor [D] — [Tools](https://opencode.ai/docs/tools/)
- Subagent: `general` ve `explore` alt ajanları `subagent` tool'u ile başlatılıyor; "child sessions with fresh context" içinde ve her zaman arka planda çalışıyorlar. Çağırmaya birincil ajan karar veriyor [D]. `steps` adım limiti var; son adımda tool'lar kaldırılıp metin özeti isteniyor [D] — [Agents](https://opencode.ai/docs/agents/)
- `instructions` dizisi, keşfedilen `AGENTS.md` dosyalarının yanında yükleniyor [D] — [Config](https://opencode.ai/docs/config/)
- Döngü koruması: OpenCode için özel bir okuma tekrarı/doom-loop koruması bu araştırmada doğrulanamadı (bkz. Gaps).

**Crush**
- v1.0.0 (10 Aralık 2026): son konuşma birebir tutulup eskisi özetleniyor; bağlam dolunca eski tool çıktısı kırpılıyor; 256 KiB üstü tek tool sonucu kırpılıp tamamı ajanın okuyabileceği bir dosyaya kaydediliyor [D] — [Releases](https://github.com/charmbracelet/crush/releases)
- Config: `auto_summarize_threshold` (1–99); ayarsızsa 200K üstü pencerelerde 20K kala, aksi halde **%80'de** özetliyor. `compaction.tail-tokens` varsayılan %15 (en fazla %25). `compaction.prune-tool-results` varsayılan `true`, **%60 dolulukta** bayat tool çıktısını kırpıyor. `observe-memory` varsayılan `false` [D] — [crush-config SKILL.md](https://raw.githubusercontent.com/charmbracelet/crush/main/internal/skills/builtin/crush-config/SKILL.md)
- Skill yolları `.agents/skills`, `.crush/skills`, `.claude/skills`, `.cursor/skills`; `context-path` listesi ayarlanabiliyor [D] — aynı kaynak. Repoda AGENTS.md var, ama Crush'ın varsayılan bağlam dosyası listesi resmi kaynakta okunamadı.
- v1.0.0 planları `.crush/plans/` altına Markdown olarak kaydediyor (kalıcı not) [D]; v0.105.0 subagent aç/kapa ayarı ekledi [D] — [Releases](https://github.com/charmbracelet/crush/releases)

### Inferences
- 64K pencerede Hermes ~48K'da sıkıştırıyor, OpenCode ~48K'da (64K − max(%15, 16K) = 48K), Crush ~51K'da (%80); Crush budamaya ~38K'da (%60) başlıyor. Üçü benzer.
- Küçük modelin tekrar okuma döngüsüne girmesine karşı açık ve belgelenmiş koruma yalnız Hermes'te var.
- Subagent'ların hiçbiri otomatik değil; 2-bit modelin "subagent kullan" kararını vermesi güvenilmez olabilir. Bunun yerine sabit, tek ajanlı akış daha öngörülebilir.

### Gaps
- OpenCode V2 ve Crush için okuma tekrarı/döngü koruması belgelenmiş mi bulunamadı.
- Crush `view` tool'unun satır limiti resmi kaynakta okunamadı.
- Hermes'in `read_file` için varsayılan satır sayfalaması (offset/limit varsayılanı) sayfada yok.

## 5. Shell yürütme yöntemi

### Takeaway
Üçü de kendi süreç tabanlı shell'ini çalıştırıyor; VS Code shell entegrasyonuna bağımlı değiller. Cline'daki terminal-entegrasyon sorunu bu ajanlarda yok.

### Cited Findings
- **Hermes**: terminal backend'leri `local` (varsayılan), `docker`, `ssh`, `singularity`, `modal`, `daytona`, `vercel_sandbox`; `terminal(command=..., background=true)` arka plan işi açıp `session_id` döndürüyor; `process` tool'u listeleme, yoklama, bekleme, log, kill ve stdin işlemleri yapıyor; `pty=true` etkileşimli CLI için; sondaki `&` arka plana çevriliyor [D] — [Tools](https://hermesagent.com/docs/user-guide/features/tools)
- **OpenCode**: `shell` tool'u var; büyük çıktı kısaltılıp tamamı yönetilen dosyada saklanıyor; oturumlar, izinler ve tool yürütme paylaşılan bir arka plan sunucusunda çalışıyor [D] — [Tools](https://opencode.ai/docs/tools/), [CLI](https://opencode.ai/docs/cli/). Yol kontrolleri yalnız sabit bir komut listesini kapsıyor (`python3 -c` proje dışına yazabiliyor) [U] — [jacar.es](https://jacar.es/en/opencode-with-local-models/)
- **Crush**: v1.0.0 etkileşimli terminal çalıştırabiliyor (klavye ajana devredilebiliyor); yerleşik Turtle coreutils (`cp`, `mv`, `grep`, `sed`...) tüm platformlarda açık; v0.103.0'dan beri bash çıktısı canlı akıyor; v0.105.0 arka plan işleri bitince ajana bildiriliyor [D] — [Releases](https://github.com/charmbracelet/crush/releases)

### Inferences
- Workspace WSL'de olduğundan en temiz kurulum, ajanı WSL içinde çalıştırıp Windows'taki sunucuya `--host 0.0.0.0` veya WSL mirrored ağ üzerinden bağlamak. Hermes dokümanı NAT modunu ayrıca uyarıyor.

### Gaps
- Crush'ın bash tool'unun gömülü bir yorumlayıcı mı yoksa sistem shell'i mi kullandığı resmi kaynakta doğrulanamadı. Turtle coreutils gömülü bir ortam olduğunu düşündürüyor [U].

## 6. Etkileşimsiz / betikli çalıştırma

### Takeaway
Üçünde de otomatik değerlendirmeye uygun tek atımlık mod var. Hermes'inki en zengini: çıkış kodları, `stream-json`, `--max-turns` ve `--ignore-rules`.

### Cited Findings
- **Hermes**: `hermes chat --oneshot -q "..."`, `-Q/--quiet`, `--format stream-json` (JSONL), `--query-file`, `-t/--toolsets`, `--yolo`, `--max-turns N`, `--ignore-user-config`, `--ignore-rules`. Çıkış kodları: 0 tamam; 1 başarısız, kısmi veya iterasyon bütçesi aşıldı; 130 kesildi. Ayrıca `hermes -z <prompt>` yalnız son yanıtı yazdırıyor ve `--usage-file` alıyor [D] — [CLI](https://hermesagent.com/docs/reference/cli-commands)
- **OpenCode**: `opencode run "..."` betik ve CI için [D]; `--standalone` özel sunucu, `--server URL` belirli bir sunucuya bağlanma [D] — [CLI](https://opencode.ai/docs/cli/). Bayraklar (`--model`, `--agent`, `--format json`) V2 sayfasında belgelenmemiş [D].
- **Crush**: `crush run "..."`, `-q/--quiet`, `-m` model, `-v` ayrıntılı log, `-C` oturumu sürdürme; stdin prompt'un önüne ekleniyor [U] — [next-docs.charm.land](https://next-docs.charm.land/crush/cli/run.html). `crush run` izin sormuyor; `-y` yalnız kök komutta [U] — [gh-aw PR #50436](https://github.com/github/gh-aw/pull/50436)

### Gaps
- OpenCode V2 `run` için JSON çıktı biçimi ve adım/maliyet raporu resmi sayfada görülmedi.

## 7. Olgunluk

### Takeaway
Yıldız ve aktivite olarak Hermes ve OpenCode çok büyük (230–270K yıldız, binlerce açık issue). Crush daha küçük (29K) ama daha düzenli (301 açık issue). Üçü de Aralık 2026'da yeni ana sürüm çıkardı.

### Cited Findings
- Hermes ~270.7k yıldız, 5k+ issue; v1.0.2 10–11 Aralık 2026 — [GitHub](https://github.com/NousResearch/hermes-agent), [Releases](https://github.com/NousResearch/hermes-agent/releases) [D]
- OpenCode ~232.5k yıldız, ~3k issue; v2.5.1 9 Aralık 2026 — [GitHub](https://github.com/anomalyco/opencode), [Releases](https://github.com/anomalyco/opencode/releases) [D]
- Crush ~29.4k yıldız, 301 issue; v1.0.0 10 Aralık 2026 — [GitHub](https://github.com/charmbracelet/crush), [Releases](https://github.com/charmbracelet/crush/releases) [D]

### Inferences
- Yeni ana sürümler regresyon riski taşıyor. Değerlendirmede sürüm sabitlenmeli ve otomatik güncelleme kapatılmalı (OpenCode için `autoupdate: false` [U] — [jacar.es](https://jacar.es/en/opencode-with-local-models/)).

### Gaps
- Issue kapanma hızı ve aylık sürüm sayısı hesaplanmadı.

## 8. Küçük veya kuantize yerel modellerle ve 32–64K bağlamla kullanım kanıtı

### Takeaway
En somut kanıt OpenCode için: Qwen3.5-4B Q4_K_M + llama-server + 32K bağlamla basit bir hata düzeltme görevi 3/3 başarılı oldu, açık uçlu görevde başarısız oldu. Hermes için kanıt daha çok "ilk mesaj bağlama sığmadı" sorunları. Crush için bulunan sorunlar çoğunlukla Ollama'nın 4K varsayılan bağlamıyla ilgili. 2-bit veya Inkling ile yayımlanmış bir deneyim yok.

### Cited Findings
- **OpenCode + Qwen3.5-4B Q4_K_M** (llama-server, `-c 32768 -np 1`, CPU): medyan hata düzeltme görevi 3/3 başarılı (4 tool çağrısı, medyan 217 s, 6.3 tok/s). Açık uçlu görevde subagent numpy ekledi, testleri yanlış dosyaya yazdı ve AGENTS.md'yi yok saydı; 12 testin 10'u yeşilde kaldı. Ollama'nın 4K varsayılanı istemi 2,050 tokene kesti ve model tool yerine düz metin döndü [U] — [jacar.es](https://jacar.es/en/opencode-with-local-models/)
- OpenCode için önerilen bağlam: blog en az 32K öneriyor [U]; gist de 32K minimum diyor [U] — [jacar.es](https://jacar.es/en/opencode-with-local-models/), [gist](https://gist.github.com/daniel-farina/87dc1c394b94e45bb700d27e9ea03193)
- OpenCode issue'su: her tur tüm konuşmanın yeniden gönderilmesi yerel modeli yavaşlatıyor (otomatik sıkıştırma talebi) [U] — [issue #15298](https://github.com/anomalyco/opencode/issues/15298)
- **Hermes**: Ollama'nın 4K varsayılanında sistem istemi ve tool şemaları tek başına sığmıyor, ilk mesaj başarısız oluyor [U] — [computingforgeeks](https://computingforgeeks.com/hermes-agent-local-model-cpu/). Ollama `/api/show` gerçek `num_ctx` değerini değil modelin maksimumunu bildiriyor; `context_length` elle verilmeli [D] — [Troubleshooting](https://hermesagent.com/docs/guides/troubleshooting-agent-quality). Üç farklı yerel modelde tekrarlanan bir askıda kalma raporu var [U] — [issue #56994](https://github.com/NousResearch/hermes-agent/issues/56994). Ev laboratuvarı karşılaştırması: OpenClaw, Hermes modelleriyle Hermes'ten daha iyi sonuç verdi [U] — [dev.to](https://dev.to/carryologist/homelab-bakeoff-openclaw-outperforms-hermes-with-hermes-models-18g4)
- **Crush**: en yaygın hata, modelin tool çağırmak yerine eylemi anlatması. Neden olarak Ollama'nın 4K varsayılanının şemaları kesmesi gösteriliyor; çözüm `OLLAMA_CONTEXT_LENGTH=65536` [U] — [localaimaster](https://localaimaster.com/blog/crush-ollama-setup). Issue #677 ("How to connect local models?") bir yapılandırma ve UI hatasıydı, tool veya bağlamla ilgili değildi [D] — [issue #677](https://github.com/charmbracelet/crush/issues/677)
- r/LocalLLaMA ve Hacker News'te bu üç ajan için doğrudan bir başlık aramalarda çıkmadı.

### Inferences
- Üç ajanda da en sık görülen yerel hata, sunucu tarafı bağlamın küçük kalması veya kesilmesi (Ollama 4K, llama.cpp `-np` bölmesi). Odana sunucusunda tek slot ve ≥64K, ve "çok uzun" durumunda sessiz kesme yerine açık hata dönmesi ajanların overflow-retry yollarını çalıştırır (OpenCode bir kez sıkıştırıp tekrar deniyor).
- 4B Q4 model basit ve tek dosyalık görevde OpenCode ile başarılı oldu. 2-bit Inkling'in ~6,400 satırlık repoda "bug var mı" görevi açık uçlu olduğundan riskli. Hermes'in okuma döngüsü koruması ve OpenCode'un `steps` limiti bu riski azaltan özellikler.
- Öneri sırası (çıkarım): hafif istem ve otomatik değerlendirme için OpenCode (`steps` + izinle tool azaltma) veya Crush (`disabled_tools`, %60 budama). Uzun oturumda döngü koruması için Hermes, ama yalnız `-t terminal,file --ignore-rules` ile ve sistem istemi ölçüldükten sonra.

### Gaps
- 2-bit kuantize modellerle veya Inkling 2 Mini ile bu ajanlardan herhangi biri için yayımlanmış rapor bulunamadı.
- Crush ve Hermes için ölçülmüş görev başarı oranları yok.
