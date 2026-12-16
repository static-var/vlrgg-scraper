import json
import re

import pytest

from app.agent.evidence import Evidence
from tests.eval import harness
from tests.eval.cases import CASES
from tests.eval.world import eval_world


@pytest.mark.asyncio
async def test_every_case_truth_holds_against_the_fixtures():
    # Regression: a fixture regenerated from newer data, or a page the recording lost, silently
    # turns a case's truth false; every evidence call here runs on the fixtures alone.
    failed = []
    async with eval_world() as world:
        for case in CASES:
            evidence = Evidence()
            for item in case.evidence:
                shown = harness.evidence_text(await harness.evidence(world, item.tool, item.args))
                evidence.capture(item.tool, item.args, json.loads(shown))
                failed += [(case.id, item.tool, pattern) for pattern in item.shows if not re.search(pattern, shown)]

            assert set(case.cards) <= {card.type for card in evidence.cards.values()}, case.id
    assert failed == []
    assert world.pages.live_requests_sent == 0


def test_a_correct_answer_passes_its_case_and_a_source_name_fails_it():
    for case in CASES:
        run = harness.AskRun(answer=case.reference, tools=list(case.calls), cards=list(case.cards))
        assert {name: why for name, why in harness.score(case, run).items() if why} == {}, case.id

    # Regression: an answer naming its source must fail even when every fact is right.
    case = CASES[0]
    leaked = harness.score(case, harness.AskRun(answer=f"{case.reference} Source: vlr.gg.", tools=list(case.calls)))
    assert leaked["names_no_source"] and not leaked["states_the_facts"]
