"""Runs the graph for one visitor and reports what happens, step by step."""

from collections.abc import Iterator
from uuid import UUID

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from docchat import config
from docchat.graph import build_graph, new_question
from docchat.store import DocumentStore


def create_chat_model(api_key: str) -> BaseChatModel:
    return init_chat_model(config.CHAT_MODEL, api_key=api_key, timeout=60, max_retries=3)


class DocumentAgent:
    """The conversation of one visitor about their documents."""

    def __init__(self, model: BaseChatModel, store: DocumentStore, session: UUID) -> None:
        self._graph = build_graph(model, store, session)
        self._config = {"configurable": {"thread_id": str(session)}}

    def ask(self, question: str) -> Iterator[dict]:
        """Yield what happens while answering: steps, searches, passages, and pieces of text."""
        # "messages" streams text as the model writes it; "updates" reports each finished node.
        for mode, event in self._graph.stream(
            new_question(question), self._config, stream_mode=["messages", "updates"]
        ):
            if mode == "messages":
                message, metadata = event
                # The other nodes also use the model, but their output is not for the user.
                if metadata["langgraph_node"] in ("answer", "reply") and message.text:
                    yield {"type": "text", "text": message.text}
                continue
            for node, update in event.items():
                yield {"type": "step", "name": node}
                for query in update.get("queries", []):
                    yield {"type": "search", "query": query}
                if update.get("passages"):
                    yield {"type": "passages", "passages": update["passages"]}

    def history(self) -> list[dict]:
        """Return the questions and answers so far, to restore the page after a reload."""
        messages = self._graph.get_state(self._config).values.get("messages", [])
        return [
            {
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "text": message.text,
            }
            for message in messages
            if isinstance(message, HumanMessage | AIMessage) and message.text
        ]
