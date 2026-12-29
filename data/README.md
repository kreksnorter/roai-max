# Corpus format

Supply your own licensed or public-domain material. Each UTF-8 JSONL line
contains either a plain text record `{"text":"..."}` for next-token pretraining,
or a `{"user":"...","assistant":"..."}` dialogue for assistant-completion training.
Plain UTF-8 .txt files are split into paragraphs. See example.jsonl for original
examples. The trainer skips oversized chat records; split long chats into turns.
The included --seed-data creates a tiny original bilingual smoke corpus (not
enough for meaningful 100M training and not enough for a 28,000-token vocabulary).

For real training, combine diverse English and Turkish prose, STEM explanations,
original dialogues, spelling variants and examples of safe user commands.
Keep private conversations, sensitive personal data and unlicensed works out.
Do not put secret API keys in data. Keep some independently sourced examples for
a true quality test beyond the automatic held-out split.
