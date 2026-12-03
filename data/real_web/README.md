# Real key photos with stated bitting (evaluation only)

Collected from public YouTube videos (mostly HelpfulLockPicker), blog/forum posts, a GitHub project report,
and conference slides (Deviant Ollam, Bill Graydon). Each `manifest.jsonl` records the source URL, the
evidence that states the bitting (overlay, narration, stamped code, author's text) and caveats. The images
belong to their creators; they are kept locally to measure accuracy and are not redistributed.

`index.json` lists every image with its physical key id and split:
- `dev`: keys in the first 23 images, used to diagnose failures.
- `test`: keys first seen afterwards, scored once with the frozen decoder.

American Lock 1100 five-pin keys are catalog type `AM5`.

Correction (December 2): the two Bill Graydon slide crops `papers/SC1_87527_src02.png` and
`SC1_52864_src02.png` had been saved under each other's names. Slide 11 shows the deep first cut on the
key captioned 87527; the files were swapped back. Results before this date score both photos against
the wrong bitting.

Note (December 3): the test split was looked at while choosing the decoder's blade-top grid, the American Lock blade height and locator v6c (RESEARCH.md section 23), so it is no longer an untouched test.
