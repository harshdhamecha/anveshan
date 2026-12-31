# Tool calls through Claude Code, version 1 (Stage 7b, Part F)

Used only when Claude Code (`claude -p`) is the agent's planner (`anveshan.agent.claude_code`). That command takes one system
prompt and one message, and we keep its own tools off, so our tools and the history are written out as text and the next
step comes back as JSON. The agent's own prompt (`agent_v<N>.md`) comes first, unchanged; this text only says how to call a
tool. The arguments are described in the JSON schema sent beside it.
Placeholders: {tools}, {history}. Never edited in place; a change is `claude_tools_v2.md`.

## system

Your tools:

{tools}

How to call a tool: reply with one JSON object that names one tool and its arguments. Only one tool per reply. Our program
runs it and sends you the conversation again with the result added. These are the only tools you have. FinalAnswer is
called in the same way.

## user

{history}

Now make your next tool call.
