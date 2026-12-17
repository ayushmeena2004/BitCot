# TripMate

An AI travel assistant that answers questions about visas, weather, packing, safety
and local customs. For each question, the LLM decides which tools it needs, TripMate
runs them, and the LLM combines the results into one answer. There is no keyword
routing or fixed script.

The guides in `data/destinations/` are the provided destination data pack: Bangkok,
Barcelona, Reykjavik and Tokyo. The pack is a simplified dataset for this assessment,
not authoritative travel or visa advice.

## Setup

Requires Python 3.10+ and an LLM that supports tool calling.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
Copy-Item .env.example .env         # then add your key to .env
```

| Provider | Settings in `.env` |
|---|---|
| OpenAI | `OPENAI_API_KEY`, and optionally `TRIPMATE_MODEL` |
| Another OpenAI-compatible service | Also set `OPENAI_BASE_URL` and that service's model name |
| Local Ollama, no key | `OPENAI_API_KEY=ollama`, `OPENAI_BASE_URL=http://localhost:11434/v1`, `TRIPMATE_MODEL=qwen3:4b`, `TRIPMATE_LLM_TIMEOUT_S=400` |

The first run downloads the local embedding model (about 80 MB). Weather needs no key.

## Run

```powershell
tripmate "What should I pack for Tokyo in December?"   # one question
tripmate                                               # chat, with follow-up questions
tripmate --quiet "Is Bangkok safe?"                      # hide the trace
```

The trace is printed to the console and written as JSON lines to `logs/tripmate.jsonl`.

## Test

```powershell
pytest            # offline: no key needed, LLM and weather API are faked
pytest -m live    # checks that the real model picks the right tools
```

The offline tests cover each tool, error handling and the full multi-tool flow. A fake LLM
cannot show that a model chooses well, so the live tests send eleven queries (single-tool,
multi-tool, no-tool and a chat follow-up) to the configured model and check which tools it
called.

## Architecture

```mermaid
flowchart TD
    User([User]) -- "1. question" --> CLI[CLI]
    CLI --> Agent["Agent loop<br/>agent.py"]
    Agent -- "2. messages + tool schemas" --> LLM["LLM provider<br/>OpenAI-compatible API"]
    LLM -- "3. tool calls, or the final answer" --> Agent
    Agent -- "4. run tool calls" --> Registry["Tool registry<br/>validates, runs, catches errors"]
    Registry --> Guide["search_destination_guide"]
    Registry --> Weather["get_weather_forecast"]
    Guide --> Store[("ChromaDB, in memory<br/>MiniLM embeddings")]
    Data["data/destinations/"] -. "chunked at startup" .-> Store
    Weather --> Meteo["Open-Meteo API"]
    Registry -- "5. results" --> Agent
    Agent -- "6. answer" --> CLI
    Agent -. "every step" .-> Trace[/"Trace: console + JSON log"/]
```

Steps 2 to 5 repeat until the model answers without asking for a tool, up to five rounds.
After that the model is called once more without tools, so it has to answer.

| Layer | Files in `src/tripmate/` | Responsibility |
|---|---|---|
| Interface | `cli.py`, `app.py` | Input and output; wiring the parts together |
| Orchestration | `agent.py`, `prompts.py` | The loop, input checks, trace events |
| LLM | `llm.py` | The only module that uses the OpenAI SDK |
| Tools | `tools/` | Names, descriptions, argument validation, safe execution |
| Business logic | `knowledge/`, `weather/` | Retrieval and weather; knows nothing about the LLM |
| Support | `config.py`, `tracing.py`, `errors.py` | Settings, log formats, error types |

## Tools as the LLM sees them

**`search_destination_guide(query)`** returns a list of text chunks.

> Search TripMate's destination guides for visa and entry rules, best time to visit, local
> customs, packing tips and safety. Covers only these cities: Bangkok, Barcelona, Reykjavik, Tokyo.
> The query must name a covered city. Each result starts with a [City | Topic] label. An empty list means the guides have nothing
> relevant. It does not contain weather data.

**`get_weather_forecast(city, date_or_month)`** returns a dictionary.

> Get expected weather for any city: conditions, average low and high in Celsius, and
> precipitation. Dates within the next 16 days use a live forecast; months and later dates use
> recent-year averages, as stated in the 'basis' field.

| Argument | Description given to the LLM |
|---|---|
| `query` | Topic plus the full city name, e.g. 'packing tips for Tokyo in winter'. Only covered cities return results. |
| `city` | City name, optionally with a country, e.g. 'Paris' or 'Paris, France'. |
| `date_or_month` | 'YYYY-MM-DD', a month such as 'December', 'today' or 'tomorrow'. Convert anything else, such as 'next Friday' or 'in winter', to one of these. |
| `reason` (both tools) | One short sentence: why this call is needed for the user's request. |

The city list comes from the ingested data. `reason` is how the trace explains *why* a tool
was called; it is logged and removed before the tool runs.

## Example runs

Record real traces with your own model (this needs `.env`):

```powershell
python scripts/record_examples.py
```

It runs a guide question, a weather question, a multi-tool packing question, an
out-of-scope request and an uncovered city, and saves each full trace to
[examples/](examples/).

## Error handling

| Situation | What happens |
|---|---|
| City not in the guides | The guide search returns nothing, so no other city's rules reach the model. It says which cities are covered and can still give the weather. |
| City unknown to the weather service | The tool returns `unknown_city`. |
| No weather data, timeout or outage | The tool returns an error code. The model answers the rest and says what is missing. |
| Unclear date, or invalid tool arguments | The error explains the accepted format, so the model can correct the call. |
| Vague question | The prompt tells the model to ask one clarifying question. |
| Booking or unrelated request | The prompt tells the model to decline and say what it can do. |
| Empty, symbol-only or very long input | Rejected before any LLM call. |
| LLM timeout, quota or bad key | The user gets a clear message. |

## Design decisions and assumptions

- **Plain tool-calling loop, no agent framework.** With two tools, the loop is short enough to
  read in one sitting, and every decision is visible and testable. LangGraph would be worth
  adding for branching flows, saved state or human approval steps.
- **OpenAI chat completions API.** Tool calling is reliable, and many other services offer the
  same API, so changing provider only needs new settings.
- **ChromaDB in memory with a local MiniLM model.** Embedding needs no key and costs nothing.
  Rebuilding 20 chunks at startup is quick and means the index never goes stale.
- **One chunk per topic section, labelled with city and topic.** Sections are already
  self-contained. Longer ones are split at sentences to fit the embedding model.
- **City filter before similarity.** Packing tips for different cities look alike to an
  embedding model, so only the covered cities named in the query are searched, ignoring
  accents. A query that names none returns nothing. This is filtering inside the retrieval
  tool; the LLM still decides which tools to call.
- **`tokenizers` pinned below 1.0.** Version 1.0 breaks Chroma's default embedder.
- **Real weather API.** Open-Meteo is free, needs no key and has real failures to handle. No
  forecast exists for a trip months away, so those use the average of the last three years and
  are labelled as such.
- **Tool failures are data.** They go back to the model as structured errors, so one failed
  tool does not lose the result of the other.
- **Assumption:** "today" is the date on the machine running TripMate.

## Known limitations

- The guides are a small simplified dataset, and visa rules change. Answers suggest checking with
  the embassy.
- Scope and grounding rules are in the prompt, so they depend on the model following them.
  Nothing checks the final answer against the tool results.
- Answer quality depends on the model. The live tests check tool choice, not wording.
- Small models sometimes leave out `reason`. The trace then says that none was given.
- The guide search needs the city's name in the query. A country ("visa for Japan") returns
  nothing unless the model rewrites it with the city, and other spellings are not matched.
- Tool calls run one after another, and chat history is lost on exit.

## Future improvements

- Check answers against the retrieved chunks, and show sources to the user.
- Grow the live tests into a scored evaluation set that also rates answer quality.
- Add city aliases, parallel tool calls and streamed answers.

## Scalability

**From 4 cities to several hundred.** Move from the in-memory index to a persistent vector
store, and re-embed only changed files. Keep filtering by city, as it limits each search to a
few chunks however large the collection gets. Resolve city names and aliases in code, and
replace the city list in the tool description with a lookup. Add keyword search and reranking
if evaluation shows retrieval getting worse.

**Avoiding redundant calls.** Identical tool calls within one question already run once. Next
would be a shared cache: geocoding results indefinitely, forecasts for about an hour, monthly
averages for much longer. Full answers could be cached by city, topic, month and nationality.
Matching on similar wording alone is risky, since "visa for Paris" has different answers for
different passports.

**Lower LLM cost.** Use a small model by default and a larger one only for hard questions. Keep
the system prompt and tool schemas identical at the start of each request to benefit from
provider prompt caching. Send fewer, shorter chunks and summarise long chats.

**Fast tool selection with many tools.** Sending every schema makes requests slower and choices
worse. Store the tool descriptions in a vector index and send only the few that match the
question, or group tools by domain behind a small router. Run independent calls in parallel.
#   B i t C o t  
 