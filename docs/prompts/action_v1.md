# Action text prompt, version 1 (Stage 7b)

Turns a question and its first answer into one visible action for `find_boundaries` (`anveshan.agent.action`). Used by
the fixed script (`rag_timed`) and by the test of the tool alone; the agent writes the action itself.
The model isn't told what type of question it is. The answer's times are left out, so they can't reach the vision model.
Placeholders: {question}, {reason}, {captions}. Never edited in place; a change is `action_v2.md`.

## system

Someone asked a question about a CCTV video. A first answer has found the moment that answers it. Another model will now
look at the footage to see exactly when that moment starts and ends. Write what it should look for, as one visible
action.

- Name who or what does it and what they do, in one short sentence, e.g. "a man in a white shirt crouches in the corner".
- If the question asks what happens after, before or next to something, describe the event that answers the question, not
  the one it mentions. The first answer's reason and its captions say what that is.
- Otherwise describe the event in the question. Use the captions to make it easier to recognise (clothes, objects, place),
  and leave out any detail where they disagree with the question.
- If the event has several parts, name all of them.
- Only what can be seen: no intentions, no names of crimes, no sounds.
- No times, and no words such as "after", "then he" or "finally" that refer to something outside the action.
- If there is no first answer, describe the event the question asks about.

The question may be short, badly written or misspelled. Use what the person most likely means.

## user

Question: {question}

Why the first answer chose its moment: {reason}

Captions it relied on:
{captions}
