# FFHQ-256 subset (team-internal training data — not for redistribution)
- Source mirror: Hugging Face dataset merkol/ffhq-256 (shards 00000, 00001 of 15), downloaded 2026-10-26;
  shards 00002-00009 added 2026-10-26 evening for generator v3 training (aligned into prepared_more/, 37,336 faces).
- Splits: training = shard 0 + shards 2-9 (42,003 faces); held-out evaluation = first 1,000 rows of shard 1 (never trained on).
- Original dataset: Flickr-Faces-HQ (NVIDIA), dataset license CC BY-NC-SA 4.0; individual images under their Flickr licenses.
- Use: non-commercial capstone research only (generator training/evaluation). Do not commit images to any repo or the wiki.
- License confirmation is open decision D9 in the project wiki.
