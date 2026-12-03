// Decoder settings shared by decode.ts and dp.ts. Mirror the globals of the same names in
// train/decode.py; web/scripts/parity.ts checks the two decoders agree with the shipped values.
export const OPTS = {
  /** Tip too close to or too far from the last cut for this family. */
  tailPen: 0.03,
  /** An unexplained cut beyond the last station. */
  extraPen: 0.03,
  extraCutCheck: true,
  dipCheck: false, // decode.py DIP_CHECK: the tip taper of real keys looked like a missed cut
  /** Only a dip past the last station that does not rise again (it can be the tip taper). */
  dipPen: 0.03,
  /** Uncut blade top. 0: the spec's top (decode.py MCAP); > 0: the measured top, normalised to 1. */
  mcap: 0,
  /** With mcap > 0: cap at the higher of the spec and measured tops (decode.py MCAP_MAX). */
  mcapMax: false,
  /** Candidate uncut tops (blade heights) with mcap 0 (decode.py TOPS): some real blanks are taller than the catalog. */
  tops: [1.0, 1.04, 1.08] as number[],
  /** Cost of a top above 1: topPrior * (top - 1)^2 (decode.py TOP_PRIOR). */
  topPrior: 1.0,
};
