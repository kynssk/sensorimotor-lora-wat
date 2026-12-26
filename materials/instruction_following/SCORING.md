# Instruction-following scoring rules

The 80 items and the scoring code are study materials created for this project.

- relaxed_correct: every required label has exactly one distinct answer anywhere in the response and that answer is correct. Extra text, identical repeats, and a missing end-of-turn marker are tolerated.
- strict_correct: relaxed_correct, and the response consists only of the required lines in the required format.
- format_ok: every required label has exactly one distinct answer in the required format, whether or not the answer is correct.

The executable scorer is `source_tree/phase2a/scripts/if_task.py`.
