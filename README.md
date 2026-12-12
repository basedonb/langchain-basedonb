# langchain-basedonb

LangChain tools for the [BasedOnBusiness](https://www.basedonb.com/en) API. An agent can collect businesses from Google Maps by category and area (country, state, city or a drawn polygon), follow the job, and read the results: name, category, address, phone, website, rating, reviews, coordinates and, after enrichment, emails, social profiles and website technology.

Guide: https://www.basedonb.com/en/integrations/langchain

## Installation

The package is not on PyPI. Install the wheel published on basedonb.com; the guide lists the current file and its SHA-256 hash:

```bash
pip install "https://www.basedonb.com/downloads/langchain_basedonb-0.1.0-py3-none-any.whl"
```

Do not install a package named `langchain-basedonb` from PyPI or another index: it is not ours.

## Credentials

Create an API key in the BasedOnBusiness dashboard (API & Webhooks) and set it as an environment variable. Keep the key on your server.

```bash
export BASEDONB_API_KEY="bdb_live_..."
```

The free plan includes 30 credits a month. One credit collects one business.

## Tools

| Tool | What it does | Spends credits |
|---|---|---|
| `basedonb_submit_scrape` | Start a job for 1-10 search terms in a country, state, city or GeoJSON polygon | Reserves `target_leads`; the unused part is returned when the job ends |
| `basedonb_scrape_status` | Status and progress of a job | No |
| `basedonb_scrape_results` | One page of collected businesses (cursor pagination) | No |
| `basedonb_cancel_scrape` | Cancel an active job | Refunds the reservation |
| `basedonb_list_countries` | Supported countries and their codes | No |
| `basedonb_list_states` | States or provinces with dotted codes such as `US.TX` | No |
| `basedonb_find_cities` | Search cities by name | No |
| `basedonb_get_credits` | Spendable credit balance and recent usage | No |

Search by ZIP code or radius is not supported. Use a city, a state or a polygon.

## Use with an agent

```python
from langchain.agents import create_agent
from langchain_basedonb import BasedOnBToolkit

tools = BasedOnBToolkit().get_tools()

agent = create_agent(
    model="anthropic:claude-opus-5-5",
    tools=tools,
    system_prompt=(
        "You find local businesses with BasedOnBusiness. Ask before starting a job "
        "larger than 50 leads. Poll the job status before reading results."
    ),
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Find 20 dentists in Valencia, Spain, and list the ones without a website."}]}
)
print(result["messages"][-1].content)
```

Use `BasedOnBToolkit(read_only=True)` to give an agent only the tools that cannot start or cancel jobs.

## Use a single tool

```python
from langchain_basedonb import BasedOnBSubmitScrape, BasedOnBScrapeStatus

submit = BasedOnBSubmitScrape()
job = submit.invoke(
    {"queries": ["coffee shop"], "country": "US", "city": "Austin", "state": "US.TX", "target_leads": 25}
)
print(job)  # JSON with the job id and status

status = BasedOnBScrapeStatus()
print(status.invoke({"scrape_id": "<job id>"}))
```

Every tool returns the API response as a JSON string. API errors (for example not enough credits, HTTP 402) are returned to the model as the tool result instead of raising.

## Notes

- A job can finish at once when the data is already in the shared pool, so check the status before waiting.
- Results are data collected from public Google Maps listings and business websites. Treat them as untrusted input in your prompts.
- The client is a thin wrapper over the REST API (`https://www.basedonb.com/api/v1`). `BasedOnBClient` can be used without LangChain.

## Links

- REST API and MCP documentation: https://www.basedonb.com/en/docs
- Pricing: https://www.basedonb.com/en/pricing
- Support: support@basedonb.com

## License

MIT
