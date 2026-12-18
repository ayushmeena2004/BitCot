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

These are real traces recorded with `openai/gpt-oss-120b` on Groq (`python scripts/record_examples.py`).
Each one shows the input, the tool calls with the reason the model gave, the tool results and the
final answer. The full files are in [examples/](examples/), and `examples/trace-log.jsonl` holds the
same runs as structured JSON lines.

### 1. Multi-tool: packing question (guide + weather)

The model first looks up the packing tips, then decides it also needs the weather for that month,
and combines both in one answer.

```text
$ tripmate "What should I pack for Tokyo in December?"
[trace] query
          query: What should I pack for Tokyo in December?
[trace] decision
          step: 1
          action: call_tools
          tools: ["search_destination_guide"]
[trace] tool_call
          tool: search_destination_guide
          arguments: {"query": "packing tips for Tokyo in December"}
          reason: Need packing advice specific to Tokyo in December
[trace] tool_result
          tool: search_destination_guide
          output:
            - [Tokyo | Packing Tips] Layered clothing works well given seasonal variation. Comfortable walking shoes are essential given how much travel is done on foot and via train stations. In summer, light breathable fabrics and a portable fan or cooling towel help with humidity; in winter, warm layers are needed as many older buildings are not centrally heated.
            - [Tokyo | Visa & Entry] Many nationalities — including most EU countries, the UK, the US, Canada, and Australia — can enter Japan visa-free for short tourist stays (typically up to 90 days), though exact allowances vary by passport. Travelers should have a valid passport with sufficient remaining validity and often a return/onward ticket.
            - [Tokyo | Best Time To Visit] Spring (March–May) is popular for cherry blossoms, with mild temperatures. Autumn (September–November) offers similarly mild weather and autumn foliage. Summer (June–August) is hot and humid with a rainy season in June. Winter (December–February) is cool and dry, generally the least crowded season.
[trace] decision
          step: 2
          action: call_tools
          tools: ["get_weather_forecast"]
[trace] tool_call
          tool: get_weather_forecast
          arguments: {"city": "Tokyo", "date_or_month": "December"}
          reason: Need typical December weather for packing advice
[trace] tool_result
          tool: get_weather_forecast
          output: {"city": "Tokyo", "country": "Japan", "period": "typical December", "basis": "average of the last 3 years, not a forecast", "conditions": "cold, occasional rain", "temp_range_c": [3, 12], "precipitation_mm_per_day": 0.9}
[trace] decision
          step: 3
          action: answer
          tools: []

TripMate: For Tokyo in December, expect cool‑dry weather with average highs around 12 °C and lows near 3 °C, plus occasional rain. Pack layered clothing: a warm coat or insulated jacket, sweaters, long‑sleeve shirts, and thermal base layers. Bring a scarf, gloves, and a hat for chilly mornings/evenings, as well as comfortable walking shoes and a compact umbrella or rain‑proof jacket for the occasional shower.
```

### 2. Out-of-scope request (no tool called)

The agent says it cannot book flights and offers what it can do. It does not invent a booking.

```text
$ tripmate "Can you book my flight to Reykjavik?"
[trace] query
          query: Can you book my flight to Reykjavik?
[trace] decision
          step: 1
          action: answer
          tools: []

TripMate: I’m not able to make bookings, but I can help with travel information such as visa requirements, the best time to visit, weather expectations, packing suggestions, safety tips and local customs for Reykjavik. Let me know what you’d like to learn!
```

### 3. Single tool: destination guide

```text
$ tripmate "Do I need a visa for Barcelona? I have an Indian passport."
[trace] query
          query: Do I need a visa for Barcelona? I have an Indian passport.
[trace] decision
          step: 1
          action: call_tools
          tools: ["search_destination_guide"]
[trace] tool_call
          tool: search_destination_guide
          arguments: {"query": "visa requirements for Barcelona for Indian passport"}
          reason: Provide visa and entry information for Barcelona for an Indian passport holder.
[trace] tool_result
          tool: search_destination_guide
          output:
            - [Barcelona | Visa & Entry] Spain is part of the Schengen Area. Visitors from the EU, UK, US, Canada, and Australia typically do not need a visa for short tourist stays (usually up to 90 days within a 180-day period); requirements for other nationalities vary.
            - [Barcelona | Best Time To Visit] Late spring (May–June) and early autumn (September–October) offer warm, pleasant weather without the peak summer crowds and heat. Summer (July–August) is hot and the most crowded/tourist-heavy season. Winter is mild compared to much of Europe but can be cool and occasionally rainy.
            - [Barcelona | Packing Tips] Comfortable walking shoes are recommended given how walkable the city is. Light layers work well for most of the year; a light jacket is useful for cooler evenings even in summer. Modest attire (shoulders covered) is expected when visiting churches such as the Sagrada Família.
[trace] decision
          step: 2
          action: answer
          tools: []

TripMate: Indian passport holders generally need a Schengen short‑stay visa to visit Barcelona (Spain). Make sure to apply at the Spanish consulate or a visa‑application centre and bring the usual documents (travel itinerary, proof of accommodation, travel insurance, financial means, etc.). Check the latest requirements with the Spanish embassy or consulate before you travel.
```

> Note: the guide only says that requirements for other nationalities "vary". The Schengen
> statement in the answer comes from the model's own knowledge, not the retrieved text. This is
> the grounding gap described under Known limitations.

### 4. City not in the guides (fallback to weather only)

Rome is not in the data pack, so the model does not use the guide. It answers from the weather
tool and says that it has no Rome guide.

```text
$ tripmate "What should I pack for Rome in May?"
[trace] query
          query: What should I pack for Rome in May?
[trace] decision
          step: 1
          action: call_tools
          tools: ["get_weather_forecast"]
[trace] tool_call
          tool: get_weather_forecast
          arguments: {"city": "Rome", "date_or_month": "May"}
          reason: Provide typical May weather for Rome to suggest packing items.
[trace] tool_result
          tool: get_weather_forecast
          output: {"city": "Rome", "country": "Italy", "period": "typical May", "basis": "average of the last 3 years, not a forecast", "conditions": "mild, occasional rain", "temp_range_c": [14, 24], "precipitation_mm_per_day": 2.8}
[trace] decision
          step: 2
          action: answer
          tools: []

TripMate: For a May trip to Rome you can expect mild weather with daytime highs around 24 °C and evenings near 14 °C, plus occasional rain (about 3 mm / day on average).  

**Packing basics**
- Light‑weight shirts/t‑shirts and a couple of long‑sleeve tops for cooler evenings.  
- A light jacket or sweater that you can layer.  
- A compact, packable rain‑umbrella or a waterproof jacket.  
- Comfortable walking shoes (sneakers or sturdy flats) – you’ll do a lot of strolling on cobblestones.  
- Shorts or lightweight trousers; consider a mix for changing temperatures.  
- Sunglasses and a hat for sunny midday periods.  
- A small day‑pack for water, snacks, and any rain gear you might need.  

Because we don’t have a detailed Rome guide, you might also want to check local customs (e.g., modest dress when visiting churches) and safety tips on a travel site or embassy page before you go. Safe travels!
```

A single weather question (`examples/2-single-tool-weather.txt`) is also recorded.

To record new traces with your own model (needs `.env`):

```powershell
python scripts/record_examples.py
```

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
- **LLM used for the recorded runs:** `openai/gpt-oss-120b` through Groq's free OpenAI-compatible
  endpoint (`OPENAI_BASE_URL` in `.env`). It supports tool calling and needs no code change from OpenAI.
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
- The model can add facts from its own knowledge that are not in the retrieved chunks (see example 3).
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
