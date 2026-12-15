# Od Ana (`odana`)

Adını Türk mitolojisindeki ateş ve ocak ana tanrıçası Od Ana'dan alır: modelin içinde yanan ateş, her makinede
yakılabilen ocak. Paket ve klasör adı `odana`.

Tek bir C++20 çekirdekten iki ürün çıkaran LLM çıkarım motoru:

- **Tarayıcı motoru:** WASM + WebGL2 + Web Worker. `file://`'dan, hiçbir şey kurmadan çalışır. WebGPU ya da
  `shader-f16` olmayan makinelerde (Linux + NVIDIA + X11, eski kartlar, uzak masaüstü) GPU'yu ya da bütün CPU
  çekirdeklerini kullanmak için.
- **Yerel motor:** Ev ve iş makinelerinde, uzun promptlu ve çok turlu araç çağırma iş yükünde llama-server'dan hızlı
  olmak; yalnızca ölçülmüş boşluklar için.

Hedef modeller: Qwen3.5, Ternary Bonsai 2.5, Gemma 4, Inkling 2 Mini.

**Durum (2026-12-04):** tasarım aşaması. Ölçüm çekirdeği (`kernels/q4.cpp`), ölçüm sayfası (`probe/`), testleri
(`tests/`) ve derleme aracı (`tools/build.py`) var.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python tools/build.py probe     # dist/probe.html: tek dosya, file://'dan açılır (Zig gerekir)
.venv/bin/pytest                          # GPU'suz Chromium'da
```

| Doküman | İçerik |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Mimari, modüller, arka uçlar, doğruluk, karar kapısı |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Araştırma bulguları ve kaynaklar |
| [docs/SERVER_TUNING.md](docs/SERVER_TUNING.md) | llama-server ölçüm planı |

Lisans: MIT ([LICENSE](LICENSE)). Üçüncü taraf parçalar (llama.cpp/ggml, stb_image) kendi lisanslarıyla:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
