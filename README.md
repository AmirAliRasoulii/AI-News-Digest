# AI & Software News Digest (Persian Telegram)

A serverless personal news curator based on the original AI-News-Digest project.
It runs on GitHub Actions every 8 hours, collects AI and software news, asks
Gemini to select and explain high-signal items in Persian, and sends them to Telegram.

## What it does

- Runs at 00:17, 08:17, and 16:17 UTC.
- Evaluates every collected candidate in Gemini batches.
- Has **no fixed output-story limit**. Every item that passes the editorial threshold is sent.
- Default editorial threshold: 7/10.
- Persian titles, summaries, technical notes, and developer-focused explanations.
- Keeps English names for models, libraries, frameworks, APIs, and technical terms.
- Deduplicates normalized URLs and very similar headlines.
- Remembers evaluated items for 45 days to reduce repeat model/repository trend alerts.
- Sends no empty digest and does not send raw headlines if Gemini fails.
- Does not mark selected stories as seen until Telegram delivery succeeds.

## Sources

Original technology feeds are retained:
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
- GitHub Trending page (HTML; GitHub does not provide an official Trending REST API)
- The Decoder RSS
- Simon Willison Atom feed
- Google Research RSS
- Google DeepMind RSS

Each source is isolated: a timeout, 403, or feed-format issue should not stop the other collectors.

## Setup

### 1. Telegram bot
1. Create a bot with @BotFather.
2. Send /start to your bot.
3. Get the chat ID from https://api.telegram.org/botYOUR_TOKEN/getUpdates.

### 2. Gemini API key
Create an API key in https://aistudio.google.com/apikey.
Gemini app subscription access and Gemini API access are separate. Confirm your
API project's current free-tier limits or claimed developer credits in AI Studio.

### 3. GitHub Actions secrets
In Settings → Secrets and variables → Actions → New repository secret, add:
- GEMINI_API_KEY
- TELEGRAM_BOT_TOKEN
- TELEGRAM_CHAT_ID

Optional repository variable:
- GEMINI_MODEL (default: gemini-2.5-flash)

### 4. Test
Open Actions → Tests and run the workflow. Then open AI News Digest and use
Run workflow for a real end-to-end test after adding the secrets.

## Tuning
- MIN_IMPORTANCE_SCORE: default 7.0. Raise it for fewer, higher-signal stories.
- LOOKBACK_HOURS: default 12, slightly longer than the 8-hour schedule to avoid gaps.
- GEMINI_MODEL: set as an Actions repository variable.
- Editorial rules live in EDITORIAL_PROMPT in digest.py.

## Cost
- GitHub Actions runs without an always-on server.
- Public RSS feeds, Hugging Face public APIs, and GitHub Trending do not require paid API keys.
- Gemini API usage is separate from the Gemini app subscription; check your project's free-tier quota or claimed credits.
- Telegram Bot API is used for message delivery.

## Development
Install dependencies and run tests:

    python -m pip install -r requirements.txt
    python -m compileall -q .
    python -m unittest discover -s tests -v

## Limitations
- RSS and community endpoints can rate-limit or change; failed sources are logged and skipped.
- GitHub Trending is a public HTML page, not a stable official API; its markup may change.
- Reddit and Hacker News are community sources, not independent verification.
- The system summarizes the feed/API information available to it; it does not bypass paywalls.
- A Gemini API outage or quota limit can leave a batch for the next run; it will not silently send low-quality raw headlines.
