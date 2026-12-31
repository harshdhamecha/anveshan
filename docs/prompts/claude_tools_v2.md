# Tool calls through Claude Code, version 2 (Stage 7b, Part F)

Changed from v1: it says that StructuredOutput is the only thing Claude can call itself, and speaks of "actions" instead of
"tools". With v1, Sonnet often called our tools directly. Claude Code refused ("No such tool available"),
Sonnet believed its tools were broken, and it guessed. The history now shows earlier replies in the reply format.

Used only when Claude Code (`claude -p`) is the agent's planner (`anveshan.agent.claude_code`). That command takes one system
prompt and one message, and we keep its own tools off, so our tools and the history are written out as text and the next
step comes back as JSON. The agent's own prompt (`agent_v<N>.md`) comes first, unchanged; this text only says how to call a
tool. The arguments are described in the JSON schema sent beside it.
Placeholders: {tools}, {history}. Never edited in place; a change is `claude_tools_v3.md`.

## system

How to use the tools in this conversation:

The tools are actions that our program carries out for you. You can't call them yourself. The only thing you can call
is StructuredOutput. In every reply, call StructuredOutput exactly once, with the one action you want next:

{"call": {"tool": "<name of the action>", "args": {<its arguments>}}}

Our program then carries out the action and sends you the conversation again with the result added. So to search,
call StructuredOutput with "tool": "search_events"; never call search_events, or any other action, directly. All actions work and stay available
for as long as they are listed here. To give your answer, use the action FinalAnswer in the same way.

The actions:

{tools}

## user

{history}

Call StructuredOutput once, with your next action.
