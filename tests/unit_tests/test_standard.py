"""LangChain standard unit tests for each tool."""

from __future__ import annotations

from typing import Any

from langchain_tests.unit_tests import ToolsUnitTests

from langchain_basedonb import (
    BasedOnBFindCities,
    BasedOnBScrapeResults,
    BasedOnBSubmitScrape,
)

PARAMS = {"api_key": "bdb_live_test"}


class TestSubmitScrapeStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BasedOnBSubmitScrape]:
        return BasedOnBSubmitScrape

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return PARAMS

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"queries": ["dentist"], "country": "ES", "city": "Valencia", "target_leads": 50}


class TestScrapeResultsStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BasedOnBScrapeResults]:
        return BasedOnBScrapeResults

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return PARAMS

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"scrape_id": "6f1c1b2e-1111-4c4c-9a9a-000000000001", "limit": 25}


class TestFindCitiesStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[BasedOnBFindCities]:
        return BasedOnBFindCities

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return PARAMS

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"country": "US", "q": "Austin", "state": "US.TX"}
