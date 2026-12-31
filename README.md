# AI & Software News Digest (Persian Telegram)

A serverless personal news curator based on the original AI-News-Digest project. GitHub Actions retains an eight-hour schedule, but scheduled delivery is disabled unless the repository variable DIGEST_SCHEDULE_ENABLED is exactly true. Manual runs default to a safe preview. The application uses the official OpenAI Chat Completions endpoint.

## Behavior

- Schedule: 05:13, 13:13, and 21:13 Tehran time (UTC+03:30), every 8 hours anchored at 13:13; gated off unless the repository owner explicitly enables DIGEST_SCHEDULE_ENABLED=true.
- Candidates are evaluated together in synchronous batches of 5 per OpenAI API request (configurable), with separate strict decisions for every candidate. This shares prompt overhead without delaying fresh headlines for asynchronous Batch API's completion window. No fixed output-story limit.
- No fixed output-story limit: only items passing the strict editorial threshold are sent.
- Default editorial threshold is 6/10. The main score is personalized to the reader: new AI models, developer tools, AI coding, agents, frameworks, APIs, strong papers, and technical benchmarks receive priority when they offer real learning or practical value. A separate industry-impact score provides general context without suppressing a highly relevant niche release. Relevant stories scoring 7 or above receive a full technical briefing; stories scoring 6.0–6.99 are included only when they have a specific, evidence-backed practical or learning value for the reader, and also receive a full brief. Stories below 6 are rejected.
- Expert-oriented Persian technical briefings: first explain what the central tool, repository, model or technology actually is and does, then what changed, the most relevant evidence and limitations, why it matters for engineering trade-offs, and a specific practical implication. Preserve English technical names, APIs, metrics, versions and benchmark names, but explain central new methods, unfamiliar abbreviations, and benchmarks in short, accessible Persian. The goal is to understand most of the technical story without looking up each term; avoid dense jargon and explain what a benchmark measures before presenting results. Clearly separate established general definitions from facts supplied by the article. Distinguish source claims from cautious analysis; the model sees the supplied excerpt, not the full linked article. Telegram starts directly with the first story and never sends a standalone digest header.
- Model names, library names, Frameworks, APIs, and technical terms remain in English.
- URL canonicalization and duplicate headline filtering.
- Strict publication-date filtering: stale or undated news and papers are rejected; HF Models and GitHub daily trends are explicitly labeled as current popularity signals, not new releases.
- A durable per-article ledger (llm_state.json) separates rejected, pending-delivery, delivered, and expired decisions; seen.json remains the 45-day delivery/dedupe history.
- No empty digest. If the LLM provider fails, raw headlines are not sent and the workflow fails visibly.
- Valid model rejections are checkpointed before being marked seen. Selected stories are marked seen only after their Telegram chunk or email delivery is confirmed.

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

Every RSS/Atom source is checked against its publication timestamp and the `LOOKBACK_HOURS` window; missing or stale dates are rejected. The run log prints fresh and skipped counts for each feed. AlphaSignal's Latest page is parsed separately using its visible relative publication age; the newsletter RSS remains as a complementary source. Reddit uses its JSON listing and `created_utc` instead of the previously failing RSS URL. Feed GETs retry only transient 429/5xx and network errors with bounded waits. HTTP 403/404 are returned to the collector without a second request; a failed source is logged and skipped without stopping other collectors.

## Setup

### Telegram
1. Create a bot with @BotFather.
2. Send /start to your bot.
3. Get the chat ID from the Telegram Bot API getUpdates endpoint using your bot token.

### OpenAI API

The digest uses the official OpenAI API base URL only:

- **LLM_BASE_URL**: optional; defaults to https://api.openai.com/v1. Custom hosts, HTTP, ports, userinfo, query strings, and alternate providers are rejected.
- **LLM_API_KEY**: required repository Secret. It is never printed or included in the checkpoint.
- **LLM_MODEL**: required for preview and deliver; it is the exact repository Variable model ID selected by the owner. check-api does not need a model. There is no model default and no automatic provider/model fallback.
- The client uses POST /chat/completions with strict Structured Outputs (json_schema). It sends max_completion_tokens, service_tier=default, and the strict schema; it does not send temperature, top_p, or legacy max_tokens.
- **LLM_REASONING_EFFORT** is optional. Empty means the parameter is omitted; non-empty values are passed as configured, without guessing compatibility.

A successful /models preflight means only that the model-list endpoint is reachable. It does not establish billing status, credit availability, support for the selected model's structured-output payload, or successful generation.

### Execution modes

Run locally with one of:

    python digest.py --mode check-api
    python digest.py --mode preview
    python digest.py --mode deliver

The CLI --mode takes precedence over RUN_MODE; the default is preview.

- **check-api** performs one GET to /models. It does not collect feeds, call Chat Completions, deliver messages, or modify state.
- **preview** may make billable Chat Completions requests, but never sends Telegram/email and never writes or prunes seen.json or llm_state.json. It is hard-capped at 10 candidate articles, 2 total POST attempts, and batch size 5, even if configured limits are higher. Telegram/SMTP credentials are not required.
- **deliver** is the only mode that may send a digest or mutate production state. It validates the selected delivery method's credentials before collection. Manual GitHub Actions delivery requires the explicit confirm_delivery=true input and the default branch. The workflow does not trigger on push or pull request.

Scheduled delivery runs from the default branch only when the repository variable DIGEST_SCHEDULE_ENABLED is exactly true. The workflow code does not change this repository setting.

### Consumption limits and retry policy

Defaults are conservative software-side limits, not account billing limits:

| Variable | Default | Meaning |
|---|---:|---|
| LLM_BATCH_SIZE | 5 | Articles per Chat Completions request |
| LLM_MAX_COMPLETION_TOKENS | 8000 | Completion token ceiling per request |
| LLM_MAX_ATTEMPTS | 2 | Total attempts per batch, including the first |
| MAX_CANDIDATES_PER_SOURCE | 15 | Per-source candidate ceiling |
| LLM_TIMEOUT_SECONDS | 120 | HTTP timeout |

Overlapping coverage is merged before editorial selection using canonical URLs and the existing normalized-headline similarity rule. The merged item retains each contributing source and its excerpt as labeled evidence, and counts against every source that contributed it. Candidates are selected round-robin across sources; all arXiv feeds share one source group. Fresh dated articles are ordered newest first, while daily trend snapshots retain collection order. Production has no global candidate cap: the per-source ceiling is 15, so the maximum considered is bounded by 15 times the number of represented source groups (with merged stories counted against each source). Every selected candidate is evaluated. The finite POST-attempt ceiling is derived as `ceil(candidate_count / LLM_BATCH_SIZE) × LLM_MAX_ATTEMPTS`, allowing each batch its configured retry allowance instead of imposing a separate fixed run-wide cap. Preview remains hard-capped at 10 total candidates and 2 POST attempts. Candidates omitted by a source or preview budget are not marked seen. There is no persistent queue for omitted candidates, so some may age out of the freshness window before the next run. These controls reduce exposure but do not impose an account-wide monetary cap; processing the full candidate pool can increase API usage and cost.

Permanent 4xx responses and quota/billing errors are not retried. Recognized transient rate limits and 5xx responses may retry within the derived per-run attempt ceiling. Retry-After is respected up to the local 60-second wait limit; longer waits stop the run. ConnectTimeout may retry within the derived ceiling. ReadTimeout is ambiguous and is not retried automatically.

### Usage reporting and optional estimate

Each readable response records its batch, attempt, returned model, status, request ID, prompt/completion/total tokens, cached input tokens, and reasoning tokens when present. Missing usage is recorded as unknown, not zero. Cached input is not double-counted, and reasoning tokens are not added a second time to completion tokens.

A USD estimate is shown only when all three owner-supplied rates are present and valid:

- LLM_INPUT_USD_PER_1M
- LLM_CACHED_INPUT_USD_PER_1M
- LLM_OUTPUT_USD_PER_1M

All are empty by default and must describe the actual selected model and service tier. The estimate is a simplified calculation, not an invoice: it excludes taxes, special pricing, credits, other projects, and unknown usage. Check actual OpenAI Usage and Billing separately. No claim is made that API use is free or included in a chat subscription.

### GitHub Actions secrets and variables

Add these repository Secrets under Settings → Secrets and variables → Actions:

- LLM_API_KEY
- TELEGRAM_BOT_TOKEN
- TELEGRAM_CHAT_ID

The workflow currently uses Telegram delivery. For a local email delivery, configure EMAIL_FROM, EMAIL_TO, and EMAIL_APP_PASSWORD in the environment; never commit them.

Set repository Variables as needed:

- LLM_MODEL — required exact model ID; no default.
- LLM_BASE_URL — optional, official OpenAI base URL by default.
- LLM_BATCH_SIZE, LLM_MAX_COMPLETION_TOKENS, LLM_MAX_ATTEMPTS
- MAX_CANDIDATES_PER_SOURCE
- LLM_TIMEOUT_SECONDS, LLM_REASONING_EFFORT, MIN_IMPORTANCE_SCORE, LOOKBACK_HOURS
- Optional estimate rates: LLM_INPUT_USD_PER_1M, LLM_CACHED_INPUT_USD_PER_1M, LLM_OUTPUT_USD_PER_1M
- DIGEST_SCHEDULE_ENABLED — schedule gate; only the exact value true enables scheduled delivery.

### Troubleshooting missing secrets
The workflow validates the LLM Secret for all modes and validates Telegram Secrets only for deliver. Preview and check-api do not require delivery credentials.
Add the required values as **Repository secrets** (not Actions variables) in this exact repository:
- `LLM_API_KEY`
- `TELEGRAM_BOT_TOKEN`
- `TELEGRAM_CHAT_ID`

If a run reports a secret as missing, re-open each secret and confirm its **Name** exactly matches the spelling above. GitHub does not reveal saved secret values, so a blank value in the run log means the secret was not injected into that workflow run. Do not paste secret values into issues, commits, or chat.

### Test
Open Actions → Tests. The test workflow runs on pushes and pull requests with read-only repository permissions and no production Secrets.
After reviewing model compatibility, actual usage, Persian output quality, and delivery, the repository owner can enable scheduled delivery by setting DIGEST_SCHEDULE_ENABLED to the exact value true. A manual deliver run is restricted to the default branch and requires confirm_delivery=true.

## Tuning
- MIN_IMPORTANCE_SCORE: default 6.0. Increase for fewer, higher-signal items.
- LOOKBACK_HOURS: default 12, slightly longer than the 8-hour schedule to avoid gaps. All RSS/Atom news, AlphaSignal Latest stories, Reddit posts, and Hugging Face Papers without a valid date inside this window are discarded. Hugging Face Models and GitHub Trending are explicitly daily popularity snapshots, not dated releases.
- LLM_BASE_URL: optional; must resolve to the official OpenAI API base URL.
- LLM_MODEL: required exact model ID as a repository Variable; no default or fallback.
- LLM_BATCH_SIZE: default `5`; preview hard-caps it at 5.
- Personalized editorial profile and scoring policy are in EDITORIAL_PROMPT in digest.py. The Telegram digest shows three independent scores: personal relevance, technical depth, and industry impact. AI engineering/research and core software engineering both receive high priority; source reliability affects confidence and how claims are framed, not just popularity.

## Editorial scoring
- **Personal relevance (0–10):** how useful the item is to a software engineer focused on AI and modern software systems.
- **Technical depth (0–10):** how much reliable technical evidence, implementation detail, architecture, benchmark context, code, or reproducible research the source provides.
- **Industry impact (0–10):** how broadly the development affects the software/AI ecosystem.
- A strong AI tool or model can score 9–10 in personal relevance even if its overall industry impact is still modest. A detailed distributed-systems case study can also score 9–10 even when it is not about AI.
- Stories scoring 7 or above and matching the reader's professional interests are selected for full technical briefs. Stories scoring 6.0–6.99 require a specific evidence-backed practical use, technical lesson, or engineering decision value; the editor must state this rationale, which is included in the digest. Scores below 6 are rejected. No fixed number of stories is imposed.

## Cost
- GitHub Actions runs without an always-on server.
- Public RSS feeds, Hugging Face public APIs, and GitHub Trending do not require paid API keys. Adding feeds does not add a subscription cost, but a larger pool of fresh candidates can increase LLM API token usage; the 12-hour freshness window, batch size, and quality threshold remain in place.
- OpenAI API usage may be billable according to the selected model and service tier. Software limits are not an account-wide billing cap; verify actual Usage and Billing in the OpenAI account.
- Telegram Bot API is used for delivery.

## Development
Install dependencies and run:

    python -m pip install -r requirements.txt
    python -m compileall -q .
    python -m unittest discover -s tests -v

## Checkpoints and recovery

llm_state.json stores public per-article input snapshots, validated decisions, fingerprints, and one of four statuses: rejected, pending_delivery, delivered, or expired. seen.json remains the 45-day dedupe/delivery history. Both files are written atomically; malformed state stops a delivery run rather than being replaced with an empty history.

A completed model batch is checkpointed immediately. Rejected decisions become seen only after the ledger write. Selected stories remain pending until their delivery is confirmed. Pending entries are recovered from their stored snapshots even when the feed no longer returns them, provided they are still fresh and their input/model/prompt/schema/generation fingerprint still matches. Delivered/rejected entries reconcile into seen.json on startup.

Telegram messages are split only at story boundaries. After each confirmed chunk, only the stories in that chunk are marked delivered. If a later chunk fails, earlier chunks remain delivered and the rest remain pending. Email stories are marked delivered only after SMTP reports success.

This is not exactly-once delivery. A process crash after Telegram accepts a message but before its checkpoint is durably written, or loss of the runner before state persistence, can still cause a duplicate. Ambiguous Telegram timeouts are not retried automatically.

The digest job has read-only repository permissions and uploads only seen.json and llm_state.json after a deliver run, including ordinary Python failure. A separate persistence job receives write permission only for the default-branch state commit. The seven-day artifact remains available if that push fails. It is not restored automatically: an owner must download it, inspect it, and manually restore the state files to the default branch. Protection conflicts are not force-pushed or auto-resolved.

## Limitations
- RSS/community endpoints can rate-limit or change; failed sources are logged and skipped.
- GitHub Trending is a public HTML page, not a stable API; its markup may change.
- Reddit and Hacker News are community sources, not independent verification.
- The digest uses feed/API text available to it and does not bypass paywalls.
- LLM API authentication, permission, model, and quota errors fail the workflow visibly; raw headlines are never sent.
