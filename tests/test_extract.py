import pytest

from graphdiet.extract import ParsedDoc, build_alias_table, evaluate, extract, extract_doc, parse_doc
from graphdiet.world import World, WorldConfig, generate


def run(*sentences: str, aliases: dict[str, set[str]] | None = None) -> set[tuple[str, str, str, int | None]]:
    doc = ParsedDoc("d1", 2020, [(f"d1.s{i + 1}", s) for i, s in enumerate(sentences)])
    table = aliases if aliases is not None else build_alias_table([doc])
    return {(t.subj, t.rel, t.obj, t.date) for t in extract_doc(doc, table)}


@pytest.fixture(scope="module")
def world() -> World:
    return generate(WorldConfig.quick(seed=5))


def test_precision_and_recall_regression_guard(
    world: World, tmp_path_factory: pytest.TempPathFactory
) -> None:
    out = tmp_path_factory.mktemp("w")
    world.save(out)
    docs = [parse_doc(p.stem, p.read_text()) for p in sorted((out / "docs").glob("*.txt"))]
    score = evaluate(((sid, f.key, f.date) for f in world.facts for sid in f.src), extract(docs))
    assert score.precision >= 0.85
    assert score.recall >= 0.85
    assert score.date_accuracy >= 0.99


def test_passive_and_apposition() -> None:
    got = run(
        "Brightline Systems, founded by Ada Lin in 2011, is privately held.",
        "Corvex Labs was acquired by Brightline Systems in 2019.",
        "Omar Fil, who took over as CEO of Corvex Labs in 2020, declined to comment.",
    )
    assert ("Ada Lin", "founded", "Brightline Systems", 2011) in got
    assert ("Brightline Systems", "acquired", "Corvex Labs", 2019) in got
    assert ("Omar Fil", "ceo_of", "Corvex Labs", 2020) in got


def test_fronted_and_hyphenated_patterns() -> None:
    got = run(
        "Born in Kelmora, Ada Lin grew up far from the coast.",
        "Zandford-based Corvex Labs reported steady sales.",
    )
    assert got == {("Ada Lin", "born_in", "Kelmora", None), ("Corvex Labs", "located_in", "Zandford", None)}


def test_pronoun_agreement_skips_other_gender() -> None:
    got = run(
        "Ada Lin joined Corvex Labs in 2001.", "Omar Fil declined to comment.", "She was born in Kelmora."
    )
    assert ("Ada Lin", "born_in", "Kelmora", None) in got


def test_pronoun_recency_picks_latest_same_gender() -> None:
    # Known hard case: recency resolves "She" to the most recent woman, not the profile's subject.
    got = run(
        "Ada Lin joined Corvex Labs in 2001.", "Clara Moreau declined to comment.", "She was born in Kelmora."
    )
    assert ("Clara Moreau", "born_in", "Kelmora", None) in got


def test_definite_description_and_short_alias() -> None:
    got = run(
        "Corvex Labs is based in Zandford.",
        "The company makes the Nova X3.",
        "Corvex acquired Brightline Systems in 2015.",
        "Ada Lin mentored Omar Fil.",
        "Fil was born in Kelmora.",
    )
    assert ("Corvex Labs", "makes", "Nova X3", None) in got
    assert ("Corvex Labs", "acquired", "Brightline Systems", 2015) in got
    assert ("Omar Fil", "born_in", "Kelmora", None) in got


def test_distractors_yield_nothing() -> None:
    assert not run(
        "Ada Lin spoke at a conference in Kelmora.",
        "Corvex Labs opened a small office in Zandford.",
        "Ada Lin visited Corvex Labs last spring.",
        "Shares of Corvex Labs rose slightly.",
    )


def test_ambiguous_global_alias_is_not_guessed() -> None:
    aliases = {"Lin": {"Ada Lin", "Wei Lin"}}
    assert not run("Lin was born in Kelmora.", aliases=aliases)
    assert run("Lin was born in Kelmora.", aliases={"Lin": {"Ada Lin"}}) == {
        ("Ada Lin", "born_in", "Kelmora", None)
    }


def test_dateline_and_sentence_ids() -> None:
    doc = parse_doc(
        "d9", "Profile: X\nPublished 2021\n\nAda Lin was born in Kelmora. She joined Corvex Labs in 2003.\n"
    )
    assert doc.year == 2021
    assert [sid for sid, _ in doc.sentences] == ["d9.s1", "d9.s2"]


def test_document_topic_wins_over_a_more_recent_mention() -> None:
    doc = ParsedDoc(
        "d1",
        2020,
        [
            ("d1.s1", "Ada Lin joined Corvex Labs in 2001."),
            ("d1.s2", "Clara Moreau declined to comment."),
            ("d1.s3", "She was born in Kelmora."),
            ("d1.s4", "Analysts expect Brightline Systems to grow next year."),
        ],
        "Profile: Ada Lin",
    )
    got = {(t.subj, t.rel, t.obj) for t in extract_doc(doc, build_alias_table([doc]))}
    assert ("Ada Lin", "born_in", "Kelmora") in got


def test_company_topic_resolves_the_company() -> None:
    doc = ParsedDoc(
        "d2",
        2020,
        [
            ("d2.s1", "Corvex Labs is based in Zandford."),
            ("d2.s2", "Analysts expect Brightline Systems to grow next year."),
            ("d2.s3", "The company makes the Nova X3."),
        ],
        "Profile: Corvex Labs",
    )
    got = {(t.subj, t.rel, t.obj) for t in extract_doc(doc, build_alias_table([doc]))}
    assert ("Corvex Labs", "makes", "Nova X3") in got


def test_topic_is_read_from_the_title() -> None:
    assert parse_doc("d3", "Profile: Ada Lin\nPublished 2020\n\nAda Lin was born in Kelmora.").title == (
        "Profile: Ada Lin"
    )
