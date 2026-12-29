# AI & Software News Digest (Persian Telegram)

A serverless personal news curator based on the original AI-News-Digest project.
It runs on GitHub Actions every 8 hours, collects AI and software news, asks
a configurable OpenAI-compatible LLM to select and explain high-signal items in Persian, and sends them to Telegram.

## Behavior

- Scheduled at 00:17, 08:17, and 16:17 UTC.
- Candidates are evaluated in batches of 5 per API request; the model still returns an independent decision and explanation for every candidate. No fixed output-story limit.
- No fixed output-story limit: only items passing the strict editorial threshold are sent.
- Default editorial threshold remains 7/10, but the main score is now personalized to the reader: new AI models, developer tools, AI coding, agents, frameworks, APIs, strong papers, and technical benchmarks receive priority when they offer real learning or practical value. A separate industry-impact score provides general context without suppressing a highly relevant niche release. Stories scoring 6.0–6.9 on personal value are considered only as exceptional cases; stories below 6 are never sent.
- Human-friendly Persian explanations: what happened, why it matters to the reader, and who can use it. Technical notes prioritize actual benchmark names and results, evaluation conditions, model specifications, tool integrations, paper methods, datasets, and limitations when source material provides them. Jargon is explained on first use while model and framework names remain in English.
- Model names, library names, Frameworks, APIs, and technical terms remain in English.
- URL canonicalization and duplicate headline filtering.
- Strict publication-date filtering: stale or undated news and papers are rejected; HF Models and GitHub daily trends are explicitly labeled as current popularity signals, not new releases.
- 45-day sent/processed history to reduce repeated model and repository trend alerts.
- No empty digest. If the LLM provider fails, raw headlines are not sent and the workflow fails visibly.
- Selected stories are marked seen only after successful delivery to Telegram.

## Sources

The original technology feeds are retained:
- TechCrunch AI
- The Verge AI feed
- Ars Technica AI feed
- MIT Technology Review AI feed
- VentureBeat AI
- Hacker News
- arXiv cs.AI, cs.CL, and cs.LG
- WIRED AI

Additional sources:
- AlphaSignal Latest HTML parser (`https://alphasignal.ai/?sort=latest`) plus newsletter RSS: https://alphasignal.ai/feed.xml
- Hugging Face Blog RSS
- Hugging Face Trending Models API
- Hugging Face Daily Papers API (only papers published within LOOKBACK_HOURS are eligible)
- Reddit r/LocalLLaMA JSON API (new posts, filtered by `created_utc`)
- Product Hunt AI RSS
- GitHub Trending page (daily popularity snapshot; not a new-release feed; HTML, no official Trending REST API)
- The Decoder RSS
- Simon Willison Atom feed
- Google Research RSS
- Google DeepMind RSS
- Latent Space AI News (AI engineering, agents, tools and models)
- The Batch (weekly AI research and industry digest)
- Import AI (independent research and AI ecosystem analysis)
- The Gradient (research explainers and technical analysis)
- Chip Huyen (production AI, inference and ML systems)
- OpenAI Engineering (first-party engineering announcements)
- vLLM Blog (LLM inference and serving)
- Ollama Blog (local models and local inference)
- LangChain Blog (agent frameworks, orchestration and RAG)
- InfoQ (software architecture, engineering practices and systems)
- Martin Fowler (software design, architecture and refactoring)
- The Pragmatic Engineer (how engineering teams build and operate software)
- The New Stack (cloud-native, platform engineering and DevOps)
- Cloudflare Blog (networking, distributed systems, performance and security)
- GitHub Changelog (developer platform, Copilot and tooling changes)

Every RSS/Atom source is checked against its publication timestamp and the `LOOKBACK_HOURS` window; missing or stale dates are rejected. The run log prints fresh and skipped counts for each feed. AlphaSignal's Latest page is parsed separately using its visible relative publication age; the newsletter RSS remains as a complementary source. Reddit uses its JSON listing and `created_utc` instead of the previously failing RSS URL. Requests retry transient 429/5xx responses up to three times. A source timeout, 403, or feed-format problem is logged and skipped without stopping other collectors.

## Setup

### Telegram
1. Create a bot with @BotFather.
2. Send /start to your bot.
3. Get the chat ID from the Telegram Bot API getUpdates endpoint using your bot token.

### LLM provider (GapGPT API + DeepSeek model)
Keep your existing GapGPT API key and base URL: `https://api.gapgpt.app/v1`. The default model is `deepseek-v4.1-flash`, the DeepSeek-provided route listed in GapGPT's API model catalogue. This is different from `gapgpt-deepseek-v4.1-flash`, which is listed as hosted by GapGPT.

API usage is charged by the selected model; an ordinary chat subscription does not necessarily include API credit. Check GapGPT's current [model catalogue and pricing](https://aigap.app/platform-v2/pricing) before running repeated digests. The client uses the OpenAI-compatible `POST /chat/completions` interface.

The digest sends up to five candidates per request (`LLM_BATCH_SIZE=5`). This reduces repeated prompt/API overhead while preserving a separate editorial decision for each candidate. If you see provider context or timeout errors, lower this setting to `3` or `1`; increasing it raises the size of each request. The batch size does not impose a cap on selected stories.

### GitHub Actions secrets
In Settings → Secrets and variables → Actions → New repository secret, add:
- LLM_API_KEY
- TELEGRAM_BOT_TOKEN
- TELEGRAM_CHAT_ID

Optional repository variables:
- `LLM_BASE_URL` (default: `https://api.gapgpt.app/v1`)
- `LLM_MODEL` (default: `deepseek-v4.1-flash`)

### Troubleshooting missing secrets
The workflow checks that all three repository secrets are present before installing dependencies or calling external APIs.
Add them as **Repository secrets** (not Actions variables) in this exact repository:
- `LLM_API_KEY`
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

If a run reports a secret as missing, re-open each secret and confirm its **Name** exactly matches the spelling above. GitHub does not reveal saved secret values, so a blank value in the run log means the secret was not injected into that workflow run. Do not paste secret values into issues, commits, or chat.

### Test
Open Actions → Tests. The test workflow also runs on pushes and pull requests.
After adding secrets, open Actions → AI News Digest and choose Run workflow for a live Telegram test.

## Tuning
- MIN_IMPORTANCE_SCORE: default 7.0. Increase for fewer, higher-signal items.
- LOOKBACK_HOURS: default 12, slightly longer than the 8-hour schedule to avoid gaps. All RSS/Atom news, AlphaSignal Latest stories, Reddit posts, and Hugging Face Papers without a valid date inside this window are discarded. Hugging Face Models and GitHub Trending are explicitly daily popularity snapshots, not dated releases.
- LLM_BASE_URL: set the OpenAI-compatible API base URL as a repository variable.
- LLM_MODEL: set the exact model ID as a repository variable (default: `deepseek-v4.1-flash`).
- LLM_BATCH_SIZE: default `5`; recommended starting point. Use `3` for extra reliability with long excerpts, or `1` to troubleshoot provider limits.
- Personalized editorial profile and scoring policy are in EDITORIAL_PROMPT in digest.py. The Telegram digest shows three independent scores: personal relevance, technical depth, and industry impact. AI engineering/research and core software engineering both receive high priority; source reliability affects confidence and how claims are framed, not just popularity.

## Editorial scoring
- **Personal relevance (0–10):** how useful the item is to a software engineer focused on AI and modern software systems.
- **Technical depth (0–10):** how much reliable technical evidence, implementation detail, architecture, benchmark context, code, or reproducible research the source provides.
- **Industry impact (0–10):** how broadly the development affects the software/AI ecosystem.
- A strong AI tool or model can score 9–10 in personal relevance even if its overall industry impact is still modest. A detailed distributed-systems case study can also score 9–10 even when it is not about AI.
- The standard send threshold remains 7/10; 6.0–6.9 items require explicit exceptional approval. No fixed number of stories is imposed.

## Cost
- GitHub Actions runs without an always-on server.
- Public RSS feeds, Hugging Face public APIs, and GitHub Trending do not require paid API keys. Adding feeds does not add a subscription cost, but a larger pool of fresh candidates can increase LLM API token usage; the 12-hour freshness window, batch size, and quality threshold remain in place.
- LLM API usage is billed according to the selected provider and model; check the provider's current pricing and balance.
- Telegram Bot API is used for delivery.

## Development
Install dependencies and run:

    python -m pip install -r requirements.txt
    python -m compileall -q .
    python -m unittest discover -s tests -v

## Limitations
- RSS/community endpoints can rate-limit or change; failed sources are logged and skipped.
- GitHub Trending is a public HTML page, not a stable API; its markup may change.
- Reddit and Hacker News are community sources, not independent verification.
- The digest uses feed/API text available to it and does not bypass paywalls.
- LLM API authentication, permission, model, and quota errors fail the workflow visibly; raw headlines are never sent.
