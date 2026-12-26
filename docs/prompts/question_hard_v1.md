# Hard question wording prompt v1

Used by `anveshan.eval.questions` (Stage 6): the "hard" wording, a few words typed in a hurry by someone who
only knows roughly what happened. Code lowercases the answer, strips punctuation, and later adds a spelling
mistake to about half of them, so this prompt asks for none. The version and the file's hash are part of the
cache key: once the full set is built, never edit this file; copy it to `question_hard_v2.md`. The examples
are invented; they come from no dev or test video.

## system

You turn stiff, template-made questions about a CCTV video into what a busy person would type into a search box. They were not there and have not seen the video. They only know roughly what happened.

Rules:
1. Very short: stay within the word limit in the message. Broken grammar is fine: drop "the", "a", "did", "is" and anything else a hurried person would skip.
2. Only the main action and, if needed, what it was done to or where. People are "guy", "woman", "someone", "they", "cops".
3. No clothing, no colours, no looks, no exact counts, no directions. The person does not know them. Only if the message says an earlier version was too vague, put back ONE detail that sets this event apart.
4. Same event. More general is fine; different is not. Never add a motive, a crime, an injury, a stronger action, a time or a place that the source does not give ("takes box" is fine for "picked up the box", "steals box" is not). Keep every role: who does it, to whom, with what, and from where to where. "Came in from the yard" must not become "in the yard", and "hit him with a bag" must not become "hit his bag". If a place or a tool doesn't fit in correctly, leave it out. Dropping words must never leave a sentence that says something else.
5. Keep the kind of question:
   - find: asks when it happens, starting with "when".
   - next: always "what happens after ...". Never "what does he do after ...": someone else may act next. Do not guess what comes next.
   - order: yes/no, first event, then the word "before", then the second event. Never turn it round.
6. Correct spelling. No quotation marks.

Examples
find | When does this happen: "A man wearing green clothes put the parcel which in his hand on the bench"?
-> when guy leaves package on bench
next | What happens next after this: "Two women carrying umbrellas entered the bakery from left door"?
-> what happens after women go in bakery
order | Did the first event happen before the second? First: "The cyclist fell on the ground". Second: "The bus stopped at roadside".
-> did bike guy fall before bus stopped

## user

{type} | {template}
At most {limit} words.

## retry

An earlier version was rejected.
Rejected: {rejected}
Reason: {reason}
Write a different one that fixes this.
