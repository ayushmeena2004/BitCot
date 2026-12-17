"""Tool: search the destination guides (RAG)."""

from pydantic import Field

from tripmate.knowledge.store import DestinationStore
from tripmate.tools.registry import ShortText, Tool, ToolArgs


class SearchGuideArgs(ToolArgs):
    query: ShortText = Field(
        description="Topic plus the full city name, e.g. 'packing tips for Tokyo in winter'. Only covered cities return results."
    )


def build_guide_tool(store: DestinationStore) -> Tool:
    def search_destination_guide(query: str) -> list[str]:
        return store.search(query)

    return Tool(
        name="search_destination_guide",
        description=(
            "Search TripMate's destination guides for visa and entry rules, best time to "
            "visit, local customs, packing tips and safety. "
            f"Covers only these cities: {', '.join(store.cities)}. "
            "The query must name a covered city. Each result starts with a [City | Topic] "
            "label. An empty list means the guides have nothing relevant. It does not contain weather data."
        ),
        args_model=SearchGuideArgs,
        func=search_destination_guide,
    )
