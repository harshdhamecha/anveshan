"""Stage 2: caption each time window with a vision-language model into structured events.

Each window is captioned independently (no neighbouring context), so any gate can be simulated
later by filtering dense captions, and one bad caption can't contaminate the next.
"""
