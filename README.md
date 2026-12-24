# InsightBot

[![InsightBot checks](https://github.com/Shreyash000007/insightbot-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Shreyash000007/insightbot-analytics/actions/workflows/ci.yml)

InsightBot turns natural-language questions into validated calculations. It handles supported requests locally with Pandas and can ask Gemini or Groq for a structured plan when the local parser needs help. The application checks the plan before execution and can verify the result against SQL.

## Example conversation

| Question | How InsightBot responds |
|---|---|
| Revenue by Region | Asks which aggregation to use |
| Sum | Calculates totals by region |
| For 2025 | Keeps the grouping and filters by year |
| Show a bar chart | Renders the filtered totals |

The example assumes a dataset with Revenue, Region and Year columns.

## Verified results

The following measurements compare two development snapshots on synthetic data. Phase 5 reduced the cost of recording intermediate agent state and shortened provider timeouts. The same scoring rules apply to both runs.

| Question set | Version | Correct | Median | P95 | Slowest | Tokens | API attempts |
|---|---|---:|---:|---:|---:|---:|---:|
| Original paraphrases | Phase 4 | 20/20 | 13.44 ms | 1,746 ms | 5,399 ms | 745 | 3 |
| Original paraphrases | Phase 5 | 20/20 | 3.57 ms | 1,180 ms | 1,254 ms | 785 | 3 |
| Expanded | Phase 4 | 36/36 | 14.02 ms | 27.35 ms | 5,632 ms | 192 | 1 |
| Expanded | Phase 5 | 36/36 | 5.43 ms | 10.95 ms | 3,322 ms | 192 | 1 |

Median agent latency fell **73.4%** on the original paraphrases and **61.3%** on the expanded set. The original run also passed four local controls, bringing its total to 24/24. The original paraphrases consumed 40 more tokens in Phase 5. Expanded token use stayed unchanged.

Times include agent routing, computation and provider retries, excluding dataset loading, UI and pacing. On the expanded run, 35 questions took the local path. The one provider call accounts for the gap between P95 and the slowest result. These are single runs on development questions. Provider response times vary.

### Reproducible evaluation

[holdout.py](holdout.py) generates 400 distinct questions across ten synthetic schemas. It uses a fixed seed, ten templates and four aggregations. SQLite computes reference answers independently. External calls are blocked. The test measures structured calculation coverage across new schemas. Free-form human questions require a separate evaluation.

| Version | Correct | Median | P95 | Provider tokens |
|---|---:|---:|---:|---:|
| Phase 4 | 400/400 | 5.80 ms | 8.33 ms | 0 |
| Phase 5 | 400/400 | 2.82 ms | 4.88 ms | 0 |

### Additional verification

| Check | Recorded result |
|---|---:|
| Python tests | 182 passed |
| Frontend security assertions | 15 passed |
| Supported calculations | 350/350 |
| Unsupported requests safely rejected | 25/25 |
| Conversation turns | 33/33 |
| SQLite result comparisons | 291/291 |
| SQL Server aggregate checks on a disposable fixture | 5/5 |
| Structured transfer queries | 48/48 |
| Eight-client local replay | 40/40 correct |
| Four-client simulated provider failover | 40/40 correct |

In a simulated timeout, the fallback provider was reached after 5 seconds, down from 15 seconds. Production connectivity, certificate verification and database permissions remain unverified. All published examples and tests use synthetic inputs.

## Run the checks

Use Python 3.13 and Node.js. Start in a clean virtual environment. No credentials or external database are needed for these commands.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover
node test_frontend_security.cjs
python holdout.py evaluation.json
```

[GitHub Actions](.github/workflows/ci.yml) runs the checks, imports the application, and tests parameterized SQL on an isolated Windows SQL Server LocalDB instance. Successful main-branch validation publishes the synthetic evaluation report for three days. The LocalDB adapter uses ODBC parameter markers. The application uses pymssql.

## How it works

- [Conversation handling](insight_dialog.py) resolves follow-ups, asks for missing information and scopes each continuation to its owner.
- [Semantic validation](semantic_plan.py) checks whether the plan matches the question. The agent can request a corrected plan.
- [SQL verification](insight_sql.py) compiles approved operations and binds filter values. A disagreement with the reference calculation stops verification.
- [Provider fallback](llm_fallback.py) limits retries, tracks usage and applies cooldowns. External processing defaults to off.
- [Observability](observability.py) records decision names, failures, durations and reported tokens. Admin access to `GET /agent/metrics` exposes a 500-execution window and 25 recent traces per worker. Metrics omit prompt and answer text. Owner-only task traces contain additional details.

## Run the service

Configure private environment variables outside version control. Set `INSIGHTBOT_AUTH_TOKENS` to a JSON mapping of usernames to objects with a random token and an analyst or admin role. Provide connection settings through the environment and expose the approved data through a restricted read-only view matching the generic schema in the code. Use a trusted certificate and a least-privilege reader.

Run `python db5.py` for the read-only connection probe, then start the local service with `waitress-serve --listen=127.0.0.1:5000 data_analysis_ollama:app`. Send authenticated requests to `POST /analyze` with a JSON question field. Pass the returned context in `X-Insight-Context` on follow-ups.

By default, conversation memory stays in process. An optional `INSIGHTBOT_CONTEXT_DB` path enables SQLite persistence. Plans can contain plaintext filter values. Use a private directory. Continuations expire after 15 minutes and the store holds up to 256 entries.

