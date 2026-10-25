# LHF3 token-pruning audit: ABANDONED MID-WAY (no verdict)

## What we tried
We wanted to check whether the many published visual-token pruning methods for vision-language models actually beat two simple baselines: keeping a random set of tokens, and keeping only the last tokens.

## What ran
Only the first test ran: the Stage-1 sweep on a T4 GPU (2026-10-20, commit e5480cb) with frozen LLaVA-1.5-7B. The TextVQA check passed (57.15 on the first 200 questions).

| metric | all 576 tokens | random 144 | last 144 | random 58 | last 58 |
|---|---|---|---|---|---|
| GQA acc | 62.8 | 58.8 | 48.7 | 55.2 | 41.3 |
| TextVQA acc | 58.2 | 51.5 | 45.9 | 48.6 | 42.9 |
| POPE F1 | 85.9 | 82.3 | 50.8 | 74.4 | 13.7 |

Random picks kept most of the accuracy at 25% of the tokens, and the spread across seeds was small. Keep-last did much worse; with 58 tokens the model answered "no" to almost everything.

## Why there is no verdict
The plan's stop rule compares these baselines with the published pruning methods. That comparison never happened. Work stopped after this sweep, and no decision was recorded.

## Lesson
Random selection is a strong baseline for token pruning, so test it first. Also write down a verdict after every block so an idea can't quietly stall.
