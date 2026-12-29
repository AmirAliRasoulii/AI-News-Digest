# AI & Software News Digest (Persian Telegram)

A serverless personal news curator based on the original AI-News-Digest project.
It runs on GitHub Actions every 8 hours, collects AI and software news, asks
a configurable OpenAI-compatible LLM to select and explain high-signal items in Persian, and sends them to Telegram.

## Behavior

- Scheduled at 00:17, 08:17, and 16:17 UTC.
- Every collected candidate is evaluated in batches.
- No fixed output-story limit: every item that passes the editorial threshold is sent.
- Default editorial threshold: 7/10.
- Persian title, summary, why-it-matters, technical note, and developer value.
- Model names, library names, Frameworks, APIs, and technical terms remain in English.
- URL canonicalization and duplicate headline filtering.
- 45-day sent/processed history to reduce repeated model and repository trend alerts.
- No empty digest. If the LLM provider fails, raw headlines are not sent and the workflow fails visibly.
- Selected stories are marked seen only after successful delivery to Telegram.

## Sources

The original technology feeds are retained:
- TechCrunch AI
- The Verge
- Ars Technica
- MIT Technology Review
- VentureBeat AI
- Hacker News
- arXiv cs.AI
- WIRED AI

Additional sources:
- AlphaSignal RSS: https://alphasignal.ai/feed.xml
- Hugging Face Blog RSS
- Hugging Face Trending Models API
- Hugging Face Daily Papers API
- Reddit r/LocalLLaMA RSS
- Product Hunt AI RSS
- GitHub Trending page (HTML; GitHub has no official Trending REST API)
- The Decoder RSS
- Simon Willison Atom feed
- Google Research RSS
- Google DeepMind RSS

A source timeout, 403, or feed-format problem is logged and skipped without stopping other collectors.

## Setup

### Telegram
1. Create a bot with @BotFather.
2. Send /start to your bot.
3. Get the chat ID from the Telegram Bot API getUpdates endpoint using your bot token.

### LLM provider (GapGPT by default)
Create an API key in your GapGPT account's API section. The default OpenAI-compatible base URL is `https://api.gapgpt.app/v1`, and the default model is `gapgpt-deepseek-v4.1-flash`.

API usage is billed according to the selected API model; do not assume an ordinary chat subscription includes API credit. Check the current model price and API balance before running repeated digests. The client uses the standard `POST /chat/completions` interface, so other OpenAI-compatible providers can be used by changing the repository variables below.

### GitHub Actions secrets
In Settings → Secrets and variables → Actions → New repository secret, add:
- LLM_API_KEY
- TELEGRAM_BOT_TOKEN
- TELEGRAM_CHAT_ID

Optional repository variables:
- `LLM_BASE_URL` (default: `https://api.gapgpt.app/v1`)
- `LLM_MODEL` (default: `gapgpt-deepseek-v4.1-flash`)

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
- LOOKBACK_HOURS: default 12, slightly longer than the 8-hour schedule to avoid gaps.
- LLM_BASE_URL: set the OpenAI-compatible API base URL as a repository variable.
- LLM_MODEL: set the exact model ID as a repository variable.
- Editorial policy is in EDITORIAL_PROMPT in digest.py.

## Cost
- GitHub Actions runs without an always-on server.
- Public RSS feeds, Hugging Face public APIs, and GitHub Trending do not require paid API keys.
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
