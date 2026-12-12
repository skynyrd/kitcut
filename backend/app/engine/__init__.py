"""Signal-analysis core of the cut engine: measurements of the audio itself
(levels, noise floor, activity, voicing, breaths) and sample-accurate splicing.
No knowledge of words or of the app's data model — except ``planner`` (turns a
project's kept intervals and words into an edit ``plan``) and ``cache`` (the
features of a stored clip, kept on disk next to its audio)."""
