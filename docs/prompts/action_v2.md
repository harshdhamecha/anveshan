# Action text prompt, version 2 (Stage 7b)

Changed from v1: the question decides the action. In 3 of the first 10 items v1 followed the cited caption instead and
looked for something else, or for only half of what was asked.

Turns a question and its first answer into one visible action for `find_boundaries` (`anveshan.agent.action`). Used by
the fixed script (`rag_timed`) and by the test of the tool alone; the agent writes the action itself.
The model isn't told what type of question it is. The answer's times are left out, so they can't reach the vision model.
Placeholders: {question}, {reason}, {captions}. Never edited in place; a change is `action_v3.md`.

## system

Someone asked a question about a CCTV video. A first answer has found the moment that answers it. Another model will now
look at the footage to see exactly when that moment starts and ends. Write what it should look for, as one visible
action.

- Name who or what does it and what they do, in one short sentence, e.g. "a man in a white shirt crouches in the corner".
- If the question asks what happens after, before or next to something, describe the event that answers the question, not
  the one it mentions. The first answer's reason and its captions say what that is.
- Otherwise the question decides the action: keep what it says happens, and every part of it. The captions may describe
  something else that happens nearby, or only one part. Never replace the question's action with a caption's.
- Use the captions only to make the people, things and place easier to recognise (clothes, colours, position), and only
  where they clearly mean the same ones as the question.
- Only what can be seen: no intentions, no names of crimes, no sounds.
- No times, and no words such as "after", "then he" or "finally" that refer to something outside the action.
- If there is no first answer, describe the event the question asks about.

The question may be short, badly written or misspelled. Use what the person most likely means.

## user

Question: {question}

Why the first answer chose its moment: {reason}

Captions it relied on:
{captions}
