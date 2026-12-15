# Key photo harvest

Labelled real photos collected from videos, forums, Reddit posts and listings. Each record is one
target key with a publisher-stated bitting. The images belong to their creators: they are kept
locally (`images/` is gitignored) and only this manifest is committed.

191 target records on 183 distinct photos, 168 key IDs (one corrected below). The publisher
ratings are 133 high and 58 medium confidence. These are source ratings, not verification.

## Files

- `images/`: one file per record. Eleven records are crops that isolate their target key (see
  below); their original photos are in `images/source/`.
- `manifest.jsonl`: one line per record. Fields from the collection: `image`, `family`, `bitting`
  (bow to tip), `key_id`, `confidence`, `width`, `height`, `n_keys_in_image`, `target_key`, `notes`,
  `warnings`, `phash` (of the source photo, so a crop keeps its source's hash). Fields added by the
  review:
  - `source`: the video, post or listing the photo came from.
  - `crop`: for cropped records, the source photo and the box (fractions of width and height).
  - `review.label_status`: `confirmed` (a stated source such as a stamp, tag, gauge, calipers,
    overlay or written code, or the label fits the photo's traced edge), `plausible` (a single tool
    reading or an inference that nothing in the photo contradicts), `unverified` (the record gives
    no source for the bitting) or `contradicted`.
  - `review.evidence`, `review.issues`: what supports the label and what to watch for.
  - `review.fit`: median residual (blade heights) of the labelled bitting fitted to the traced
    edge, with the best alternative tried (the decoder's reading, the label one step deeper or
    shallower in every cut, or the label reversed).
  - `use`: `train` (may be used for training labels), `eval` (evaluation only) or `exclude`, with
    `use_reason`.

## Review (December 15)

Every photo was checked by eye next to its straightened blade crop, and every record with a usable
trace was fitted with its label and the alternatives above using the shipped models. For each
source with more than one label, every label was also fitted to every photo, which finds records
whose photo shows a different key from the same source.

Findings, against the original manifest (SHA-256
`dc15318758b458ea3a41f0b5127e8fb7ca8c75f7f83558c802f114daf452bcc5`):

- **One label contradicted.** `SC1_41476_forums_004` (top master key 41476, identity inferred from
  context) shows a key whose traced edge fits 25818, the operating key from the same video (0.019),
  not 41476 (0.094). Excluded.
- **Key ID conflict resolved.** Lines 145 and 146 (`yt_8cw5ZwoDMUk_k1`) are two different keys from
  one video: 38461 is captioned as the change key for the first lock, and 25818 is the operating key
  gauged later. Each photo fits only its own label (0.017 and 0.022 against 0.08). 25818 is now
  `yt_8cw5ZwoDMUk_k2`.
- **Duplicate photos given their own targets.** Seven BEST7 photos were each labelled twice (the A
  working key and the B control key on one ring), and one Schlage photo twice (two keys on paper).
  The pipeline traces one key per photo, so on the whole photo it always read the A key and every B
  label scored as a miss. Each B record and both Schlage records are now crops of their own key, and
  the label fits the crop far better than the other key's label (for example BEST7 1012611: 0.007
  against 0.094). The BEST7 tip-to-bow conversion was checked the same way: the A labels fit their
  key (0.007 to 0.024) and their reversals do not (0.04 to 0.06). Two control keys, 1012611 and
  8988961, decode exactly on their crops.
- **Two multi-key photos traced the wrong key.** `SC1_37632_forums_008` traced the 53452 key beside
  it (0.0045) and `SC1_66594_research_011` traced its 44774 partner (0.0064). Crops of the target fit
  their own labels (0.016 and 0.006 against 0.080 and 0.050).
- **Key counts corrected** on seven records: a Kwikset space-and-depth set filmed with uncut blanks
  in the background (2 to 4 keys, recorded as 1) and a decoder demo with eight keys laid out.
- **No source for the bitting** on four records rated high (`SC1_07924` x2, `SC1_49227`,
  `WR6_725940`), and none of their traces supports the label. Excluded.
- **Same key as an older test set** on four records (`KW1_31321` x2, `SC1_67355_talks_002`,
  `SC4_141572_codecut_004`). Excluded, as before.
- **Labels confirmed although the model reads them one step off.** AM5 35246 (per-cut caliper
  check), American 362562 (bow stamp and code cut), AM5 52337 (tag) and SC1 88746 (factory stamp and
  gauge) all fit a uniformly deeper bitting slightly better. The independent sources agree with the
  label, so this is the spec or the blank height, not the label.
- **Real keys beyond the catalog MACS**, visible in the photo: KW1 16161, AM5 56382 and SC4 909090
  (a novelty key with three cuts at 9 alternating with uncut 0).
- **Depth system assumed** on three records (a Brinks padlock read as Master 4-pin, a Master Lock
  deadbolt read as Kwikset, and a Lishi M1 convention where a gauge disagreed). Kept as plausible.
- **Atypical photos**: eleven keys lying on an electronic decoder screen that draws a template or
  digits under the blade, and two presentation slides. Evaluation only.

Result: 147 confirmed, 39 plausible, 4 unverified and 1 contradicted; 128 records may be used for
training, 54 are evaluation only (39 of them because several keys are fully in frame) and 9 are
excluded.

## Splits

`train/pseudo_keyharvest.py` assigns train, val and test so that every record sharing a source, key
ID, stated key or photo hash is in one split (115, 37 and 39 records). `--eval-dirs` writes
`eval_train/`, `eval_val/` and `eval_test/` with links to the non-excluded photos of each split.
The v1.3.0 models were trained on an earlier split; RESEARCH.md section 29 gives their score on the
test records whose sources they never saw.
