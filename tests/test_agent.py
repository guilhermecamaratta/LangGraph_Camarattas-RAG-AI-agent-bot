import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from docchat import config
from docchat.agent import DocumentAgent
from docchat.graph import Plan, Review


class ScriptedModel(GenericFakeChatModel):
    """Gives prepared replies, one per call, and keeps the prompts it received."""

    prompts: list = []

    def with_structured_output(self, schema, **kwargs):
        def reply(messages):
            self.prompts.append(messages)
            result = next(self.messages)
            assert isinstance(result, schema)
            return result

        return RunnableLambda(reply)

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def scripted(*replies) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies), disable_streaming=True)


def plan(*queries: str, reply: str = "") -> Plan:
    return Plan(language="English", question="Question", queries=list(queries), reply=reply)


ENOUGH = Review(enough=True, queries=[])


def steps(events) -> list[str]:
    return [event["name"] for event in events if event["type"] == "step"]


def test_agent_searches_then_answers(store, session):
    store.add_file(session, "policy.txt", b"Employees get 25 vacation days")
    model = scripted(plan("vacation days"), ENOUGH, AIMessage("25 days [policy.txt]"))

    events = list(DocumentAgent(model, store, session).ask("How much vacation?"))

    passage = {"source": "policy.txt", "text": "Employees get 25 vacation days"}
    assert [event for event in events if event["type"] != "step"] == [
        {"type": "search", "query": "vacation days"},
        {"type": "passages", "passages": [passage]},
        {"type": "text", "text": "25 days [policy.txt]"},
    ]
    assert steps(events) == ["understand", "search", "review", "answer"]
    assert "[policy.txt]\nEmployees get 25 vacation days" in model.prompts[-1][-1].text


def test_agent_searches_again_when_information_is_missing(store, session):
    store.add_file(session, "policy.txt", b"Employees get 25 vacation days")
    missing = Review(enough=False, queries=["annual leave"])
    model = scripted(plan("holidays"), missing, AIMessage("25 days"))

    events = list(DocumentAgent(model, store, session).ask("How much vacation?"))

    assert steps(events) == ["understand", "search", "review", "search", "review", "answer"]
    # Both searches found the same passage, and the model receives it once.
    assert model.prompts[-1][-1].text.count("25 vacation days") == 1


def test_question_with_two_parts_runs_two_searches(store, session):
    store.add_file(session, "a.txt", b"Vacation is 25 days")
    store.add_file(session, "b.txt", b"The budget is 1500 dollars")
    model = scripted(plan("vacation", "budget"), ENOUGH, AIMessage("Both"))

    events = list(DocumentAgent(model, store, session).ask("Vacation and budget?"))

    assert steps(events) == ["understand", "search", "search", "review", "answer"]
    assert "25 days" in model.prompts[-1][-1].text
    assert "1500 dollars" in model.prompts[-1][-1].text


def test_unclear_question_gets_a_reply_without_searching(store, session):
    model = scripted(plan(reply="Which policy do you mean?"))

    events = list(DocumentAgent(model, store, session).ask("What about that one?"))

    assert steps(events) == ["understand", "reply"]
    assert {"type": "text", "text": "Which policy do you mean?"} in events


def test_agent_answers_after_the_last_search_round(store, session):
    store.add_file(session, "a.txt", b"some text")
    missing = Review(enough=False, queries=["more"])
    reviews = [missing] * (config.MAX_SEARCH_ROUNDS - 1)
    model = scripted(plan("first"), *reviews, AIMessage("Best answer so far"))

    events = list(DocumentAgent(model, store, session).ask("Question"))

    assert steps(events).count("search") == config.MAX_SEARCH_ROUNDS
    assert {"type": "text", "text": "Best answer so far"} in events


def test_conversation_continues_on_another_server(store, session):
    store.add_file(session, "policy.txt", b"Employees get 25 vacation days")
    first = scripted(plan("vacation"), ENOUGH, AIMessage("25 days"))
    list(DocumentAgent(first, store, session).ask("How much vacation?"))

    # A new agent object, as when the next request reaches a different Vercel instance.
    second = scripted(plan(reply="You're welcome"))
    agent = DocumentAgent(second, store, session)
    list(agent.ask("Thanks"))

    prompt = second.prompts[0]
    assert [m.text for m in prompt[1:]] == ["How much vacation?", "25 days", "Thanks"]
    assert "25 vacation days" not in json.dumps([m.text for m in prompt])
    assert agent.history()[-1] == {"role": "assistant", "text": "You're welcome"}


def test_passages_do_not_leak_into_the_next_question(store, session):
    store.add_file(session, "policy.txt", b"Employees get 25 vacation days")
    first = scripted(plan("vacation"), ENOUGH, AIMessage("25 days"))
    list(DocumentAgent(first, store, session).ask("How much vacation?"))

    agent = DocumentAgent(scripted(plan(reply="Hi")), store, session)
    list(agent.ask("Hello"))

    assert agent._graph.get_state(agent._config).values["passages"] == []
