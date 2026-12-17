import pytest

from conftest import DATA_DIR
from tripmate.errors import ConfigError
from tripmate.knowledge.chunking import MAX_CHUNK_CHARS, load_chunks, parse_guide
from tripmate.tools.destination_guide import build_guide_tool


@pytest.fixture
def search(store):
    return build_guide_tool(store).func


@pytest.mark.parametrize(
    ("query", "label"),
    [
        ("visa requirements for Barcelona", "[Barcelona | Visa & Entry]"),
        ("what to pack for Tokyo in winter", "[Tokyo | Packing Tips]"),
        ("is tipping expected in Reykjavik", "[Reykjavik | Local Customs]"),
        ("is Bangkok safe", "[Bangkok | Safety & Health]"),
        ("best time to visit tokyo", "[Tokyo | Best Time To Visit]"),
    ],
)
def test_best_chunk_comes_first(search, query, label):
    assert search(query)[0].startswith(label)


def test_official_pack_gives_one_chunk_per_city_and_topic():
    chunks = load_chunks(DATA_DIR)
    assert {c.city for c in chunks} == {"Bangkok", "Barcelona", "Reykjavik", "Tokyo"}
    assert len({(c.city, c.topic) for c in chunks}) == len(chunks) == 20


def test_named_city_excludes_other_cities(search):
    assert all(text.startswith("[Bangkok |") for text in search("Bangkok packing tips"))


def test_every_named_city_gets_results(search):
    results = search("compare safety in Tokyo and Barcelona")
    assert {text.split(" |")[0] for text in results} == {"[Tokyo", "[Barcelona"}


def test_accented_city_name_matches(search):
    results = search("packing tips for Reykjavík")
    assert results and all(text.startswith("[Reykjavik |") for text in results)


@pytest.mark.parametrize("query", ["visa requirements for Rome", "sort a list in python"])
def test_uncovered_query_returns_nothing(search, query):
    assert search(query) == []


def test_parse_skips_preamble_and_untitled_files():
    text = "DESTINATION GUIDE: OSLO, NORWAY\n\nNote: x.\n\nSAFETY & HEALTH\nSafe."
    assert [(c.city, c.topic, c.body) for c in parse_guide(text)] == [
        ("Oslo", "Safety & Health", "Safe.")
    ]
    assert parse_guide("Data Pack\n\nREADME text.") == []


def test_long_section_is_split_without_losing_text():
    text = " ".join(f"This is sentence number {i}." for i in range(100))
    chunks = parse_guide(f"DESTINATION GUIDE: OSLO\nSAFETY\n{text}")
    assert len(chunks) > 1
    assert all(len(c.body) <= MAX_CHUNK_CHARS for c in chunks)
    assert " ".join(c.body for c in chunks) == text


def test_empty_data_folder_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="No destination guides"):
        load_chunks(tmp_path)
