import pytest
import yaml

from graphdiet.extract import parse_doc
from graphdiet.graph import KnowledgeGraph
from graphdiet.serialize import fact_cost, fact_yaml, render_facts, tokens
from graphdiet.world import World, WorldConfig, generate


@pytest.fixture(scope="module")
def world() -> World:
    return generate(WorldConfig.quick(seed=6))


def test_graph_nodes_carry_provenance_and_cost(
    world: World, tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("w")
    world.save(out)
    kg = KnowledgeGraph.build(out / "docs")
    g = kg.to_networkx()
    facts = [n for n, d in g.nodes(data=True) if d["kind"] == "fact"]
    assert len(facts) == len(kg.facts) > 0.85 * len(world.facts)
    node = g.nodes[facts[0]]
    for attr in ("relation", "date", "source_doc", "sentence_id", "tokens"):
        assert attr in node
    f = kg.facts[0]
    assert f.tokens == tokens(fact_yaml(f.view())) == fact_cost(f.view())
    assert g.has_edge(f"e:{f.subj}", f"f:{f.id}") and g.has_edge(f"f:{f.id}", f"e:{f.obj}")


def test_save_load_round_trip(world: World, tmp_path: object) -> None:
    import pathlib

    kg = KnowledgeGraph.oracle(world)
    path = pathlib.Path(str(tmp_path)) / "g.pkl"
    kg.save(path)
    again = KnowledgeGraph.load(path)
    assert again.facts == kg.facts and again.kinds == kg.kinds


def test_oracle_graph_holds_every_statement(world: World) -> None:
    kg = KnowledgeGraph.oracle(world)
    assert len(kg.facts) == sum(len(f.src) for f in world.facts)


def test_alias_matcher_links_question_entities(world: World) -> None:
    kg = KnowledgeGraph.oracle(world)
    for q in world.questions[:200]:
        linked = kg.link(q.text)
        for e in q.entities:
            if e in kg.kinds:
                assert e in linked, (q.text, linked)


def test_serialisation_is_stable_and_round_trips(world: World) -> None:
    kg = KnowledgeGraph.oracle(world)
    views = [f.view() for f in kg.facts[:300]]
    text = render_facts(views)
    assert render_facts(list(reversed(views))) == text
    data = yaml.safe_load(text)
    assert isinstance(data, dict)
    count = sum(len(v) if isinstance(v, list) else 1 for fields in data.values() for v in fields.values())
    assert count == len(views)
    # grouping never costs more than the facts' individual costs
    assert tokens(text) <= sum(fact_cost(v) for v in views)


def test_parse_doc_handles_missing_dateline() -> None:
    assert parse_doc("d1", "Title\n\nAda Lin was born in Kelmora.").year == 0
