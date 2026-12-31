from uuid import uuid4

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from docchat import config
from docchat.agent import DocumentAgent


class ScriptedModel(GenericFakeChatModel):
    """Replies with prepared messages and keeps the prompts it received."""

    prompts: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, *args, **kwargs):
        self.prompts.append(messages)
        return super()._generate(messages, *args, **kwargs)


def scripted(*messages) -> ScriptedModel:
    return ScriptedModel(messages=iter(messages), disable_streaming=True)


def search_call(query: str, call_id: str = "1") -> AIMessage:
    call = {"name": "search_documents", "args": {"query": query}, "id": call_id}
    return AIMessage(content="", tool_calls=[call])


def test_agent_searches_then_answers(store, session):
    store.add_file(session, "policy.txt", b"Employees get 25 vacation days")
    model = scripted(search_call("vacation days"), AIMessage("25 days [policy.txt]"))

    events = list(DocumentAgent(model, store, session).ask("How much vacation?"))

    assert events == [
        {"type": "search", "query": "vacation days"},
        {
            "type": "passages",
            "passages": [{"source": "policy.txt", "text": "Employees get 25 vacation days"}],
        },
        {"type": "text", "text": "25 days [policy.txt]"},
    ]
    assert "[policy.txt]\nEmployees get 25 vacation days" in model.prompts[1][-1].content


def test_conversation_continues_on_another_server(store, session):
    list(DocumentAgent(scripted(AIMessage("Hello Ana")), store, session).ask("I am Ana"))

    # A new agent object, as when the next request reaches a different Vercel instance.
    model = scripted(AIMessage("Ana"))
    agent = DocumentAgent(model, store, session)
    list(agent.ask("What is my name?"))

    assert [m.content for m in model.prompts[0][1:]] == [
        "I am Ana",
        "Hello Ana",
        "What is my name?",
    ]
    assert agent.history()[-1] == {"role": "assistant", "text": "Ana"}


def test_passages_from_earlier_questions_are_not_sent_again(store, session):
    store.add_file(session, "policy.txt", b"Employees get 25 vacation days")
    model = scripted(search_call("vacation"), AIMessage("25 days"), AIMessage("You're welcome"))
    agent = DocumentAgent(model, store, session)

    list(agent.ask("How much vacation?"))
    list(agent.ask("Thanks"))

    during_first, during_second = model.prompts[1:]
    assert any("25 vacation days" in message.text for message in during_first)
    assert not any("25 vacation days" in message.text for message in during_second)
    assert "25 days" in [message.text for message in during_second]


class RestlessModel(ScriptedModel):
    """Keeps searching for as long as it has tools."""

    def bind_tools(self, tools, **kwargs):
        return RestlessModel(
            messages=iter([search_call("more", str(uuid4()))]), disable_streaming=True
        )


def test_agent_answers_at_the_search_limit(store, session):
    store.add_file(session, "a.txt", b"some text")
    model = RestlessModel(messages=iter([AIMessage("Best answer so far")]), disable_streaming=True)

    events = list(DocumentAgent(model, store, session).ask("Question"))

    searches = [event for event in events if event["type"] == "search"]
    assert len(searches) == config.MAX_MODEL_CALLS_PER_QUESTION - 1
    assert events[-1] == {"type": "text", "text": "Best answer so far"}
