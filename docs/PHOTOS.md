# Contributing key photos

LockDecoder is trained mostly on rendered keys. Its accuracy on real phone photos is still low, and
the main reason is a lack of real photos whose cuts are known. Photos of keys with a known code are
the most useful contribution anyone can make. This page explains what helps most and how the
photos are used.

## Which keys

- Any key of a supported type (see the key-type list in the app): Schlage, Kwikset, Sargent,
  Weiser, Arrow, BEST, Yale, Master, American Lock, Corbin Russwin, Lockwood.
- Keys whose code you know for certain: the code stamped on the head, a code card, a locksmith's
  record, or a key gauge reading. Say which.
- Prefer keys that no longer open anything you use: old keys after a rekey, spares for a lock you
  replaced, practice locks, or blanks cut to a code you chose. A photo plus a code is enough to cut a
  working copy, so never send a key to a lock in use together with anything that identifies where
  that lock is.

## What to send for each key

1. The key type (brand and number of cuts, for example "Kwikset 5-pin") and the code, cut 1 nearest
   the head.
2. How you know the code (stamp, card, gauge, locksmith).
3. Several photos of the same key:
   - flat on a plain surface, shot straight down, the key filling most of the frame;
   - the same, on a patterned or cluttered surface;
   - held between your fingers;
   - tilted a little (about 15 degrees);
   - the other side.
   Different rooms and light (daylight, indoor light, the flash off and on) help more than many
   photos in one setting.
4. Original files from the phone's camera app. Messaging apps shrink and recompress photos, so share
   them through a file link or as email attachments instead, and do not crop or edit them.

A key per folder, or file names such as `KW1_25341_flat.jpg` (type, code, anything), keeps photos
and codes together.

## How the photos are used

- Photos and codes are kept private. They are not published or committed to this repository; only
  overall accuracy numbers are.
- Each key is assigned once, before any training, to the training, development or test photos, and
  all photos of one key stay in the same group. Test keys are never trained on or used to tune the
  app, so their scores are an honest estimate of accuracy on new photos.
- Every code is checked against the photos by a second person before it is used, and keys whose
  code cannot be confirmed are left out.
- Photos are deleted on request.

## Why so many

Claims like "99% of Kwikset keys read correctly" need a lot of evidence: with no misreads, about 300
different keys of a type are needed before such a claim holds with 95% confidence, and a 10-point
improvement between two versions takes about 170 independent keys to show. Every key helps, and
types other than Schlage and Kwikset have almost no real test photos yet.
