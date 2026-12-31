"""A model on our own server (vLLM or llama.cpp), as the agent's planner."""

from __future__ import annotations

import json

from langchain_core.messages.ai import add_usage
from langchain_core.outputs import ChatResult
from langchain_openai import ChatOpenAI

from anveshan.agent.answer import described_format, held_to, strict_answer_schema


class LocalPlanner(ChatOpenAI):
    """Whenever the planner answers, the server is made to write a valid answer.

    "You must call this tool" is not enough: vLLM ignores it for Gemma (its parser has supports_required_and_named =
    False), and Gemma then called tools it wasn't offered, answered in plain text or filled in fields that must be null.
    So an answer is held to RAG's answer format instead, and handed to the loop as the tool call it stands for:
    - the answer is the only tool left (the forced last step): asked for in that format straight away;
    - the planner chose to answer, with the tool or in plain text: its reply only says that it is done, and the answer
      is asked for again in that format. Both calls count in the step's tokens.
    """

    answer_tool: str = "FinalAnswer"  # the loop's class of that name
    yes_no_only: bool = False  # set by the loop for one question (models.only_yes_no)
    format_field: str = "structured_outputs"  # vLLM's; llama.cpp's is "json_schema"
    describe_format: bool = False  # also tell the model the format, at the end of the system message

    # gpt-oss expects to see what it thought before its earlier tool calls. LangChain drops that text in both directions.
    # Only a server that returns it separately (llama.cpp's reasoning_content) is affected.
    def _create_chat_result(self, response, generation_info=None) -> ChatResult:
        out = super()._create_chat_result(response, generation_info)
        raw = response if isinstance(response, dict) else response.model_dump()
        for g, choice in zip(out.generations, raw["choices"], strict=True):
            if thought := choice["message"].get("reasoning_content"):
                g.message.additional_kwargs["reasoning_content"] = thought
        return out

    def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        for m, sent in zip(self._convert_input(input_).to_messages(), payload["messages"], strict=True):
            if thought := m.additional_kwargs.get("reasoning_content"):
                sent["reasoning_content"] = thought
        return payload

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        names = [t["function"]["name"] for t in kwargs.get("tools") or []]
        if self.answer_tool not in names:  # RAG, which asks for the format itself
            return await super()._agenerate(messages, stop, run_manager, **kwargs)
        first = None
        if len(names) > 1:
            out = await super()._agenerate(messages, stop, run_manager, **kwargs)
            first = out.generations[0].message
            called = [c["name"] for c in first.tool_calls]
            if called and self.answer_tool not in called:
                return out
        kwargs = {k: v for k, v in kwargs.items() if k not in ("tools", "tool_choice", "parallel_tool_calls")}
        kwargs["extra_body"] = {**(self.extra_body or {}), **held_to(self.format_field, strict_answer_schema(yes_no_only=self.yes_no_only))}
        if self.describe_format:
            if messages[0].type != "system":
                raise ValueError("describe_format needs a system message to add the format to")
            told = messages[0].model_copy(update={"content": f"{messages[0].text}\n\n{described_format(self.yes_no_only)}"})
            messages = [told, *messages[1:]]
        out = await super()._agenerate(messages, stop, run_manager, **kwargs)
        msg = out.generations[0].message
        if first is not None:
            msg = msg.model_copy(update={"usage_metadata": add_usage(first.usage_metadata, msg.usage_metadata)})
        try:
            args = json.loads(msg.text)
        except json.JSONDecodeError:  # cut off: the loop sees a reply without an answer and asks once more
            pass
        else:
            call = {"name": self.answer_tool, "args": args, "id": f"answer-{msg.id}", "type": "tool_call"}
            msg = msg.model_copy(update={"content": "", "tool_calls": [call]})
        out.generations[0].message = msg
        return out
