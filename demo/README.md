---
title: Keyword Lens
emoji: 🔎
colorFrom: yellow
colorTo: orange
sdk: static
pinned: false
license: mit
---

# Keyword Lens

A tiny, dependency-free keyword extractor for English text. Paste a paragraph
into the demo and it ranks the words that carry the topic, ignoring common
stop words. Everything runs in your browser; no text is uploaded.

- **Source code, CLI, and tests:** https://github.com/ashleyiley/keyword-lens
- **How it works (v0.1):** lowercase tokenization, stop-word removal, then
  frequency ranking with alphabetical tie-breaking and normalized scores.
- **Roadmap:** two-word phrases and TF-IDF (v0.2), CSV batch mode (v0.3),
  evaluation notes (v0.4).

MIT licensed.
