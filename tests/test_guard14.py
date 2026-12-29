from open_telco_rag.challenge.questions import ChallengeQuestion

from telco.guard14 import plans, route


def test_protect_quoted_propositions() -> None:
    def choice(text: str) -> str:
        return route(ChallengeQuestion("qid", text, {}))

    assert choice('The definition of "term" is "example".') == "balanced"
    assert choice('The following description does not define "value": text.') == "concise"
    assert choice("How often is the terminal notified?") == "natural"
    assert choice("The UE ____ transmit the message.") == "natural"
    assert (
        choice('Express the value in "The delay is [value]." after unit conversion.') == "natural"
    )
    assert len(plans()) == 4
