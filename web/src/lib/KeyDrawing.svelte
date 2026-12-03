<script lang="ts">
  // A Schlage SC1 key drawn from its published spec (inches): shoulder stop, first cut 0.231,
  // spacing 0.156, root depth 0.335 - 0.015 x code, 100 degree cutter with a 0.031 flat, blade
  // height 0.343. Cut positions are dimensioned from the shoulder, as on a locksmith's spec card.
  let { code = [3, 6, 1, 5, 2], active = false }: { code?: number[]; active?: boolean } = $props();

  const H = 0.343, FIRST = 0.231, SP = 0.156, FLAT = 0.031;
  const SLOPE = 1 / Math.tan((50 * Math.PI) / 180);
  const root = (c: number) => 0.335 - 0.015 * c;
  const xs = $derived(code.map((_, i) => FIRST + i * SP));
  const TIP = 1.04, TAPER = 0.94, TIP_Y = 0.12;

  // Inches to drawing units, y up.
  const K = 400;
  const X = (x: number) => +(x * K).toFixed(1);
  const Y = (y: number) => +(-y * K).toFixed(1);

  function top(x: number): number {
    let y = H;
    xs.forEach((xi, i) => { y = Math.min(y, root(code[i]) + Math.max(0, Math.abs(x - xi) - FLAT / 2) * SLOPE); });
    if (x > TAPER) y = Math.min(y, H - ((x - TAPER) / (TIP - TAPER)) * (H - TIP_Y));
    return y;
  }

  // Head: a shield flaring out from the collar, corners eased. inset > 0 traces the bevel line.
  function head(inset: number): string {
    const P = (x: number, y: number) => `${X(x)},${Y(y)}`;
    const L = -0.86 + inset, T = 0.54 - inset, B = -0.2 + inset, R = -0.3 - inset * 0.4, r = 0.12 - inset;
    return `L${P(R, T)} L${P(L + r, T)} Q${P(L, T)} ${P(L, T - r)} L${P(L, B + r)} Q${P(L, B)} ${P(L + r, B)} L${P(R, B)}`;
  }
  const bevel = $derived.by(() => {
    const P = (x: number, y: number) => `${X(x)},${Y(y)}`;
    return `M${P(-0.2, 0.37)} ${head(0.05)} L${P(-0.2, -0.03)}`;
  });

  const outline = $derived.by(() => {
    const p: string[] = [];
    // Blade top edge from the tip back to the shoulder, then the head, then the blade back.
    for (let x = TIP; x >= 0; x -= 0.0025) p.push(`${X(x)},${Y(top(x))}`);
    const P = (x: number, y: number) => `${X(x)},${Y(y)}`;
    // Collar wider than the blade, then a flared head (shoulder stop on the bitting side).
    return `M${P(1.0, 0)} L${P(TIP, TIP_Y - 0.02)} L${p.join(' L')}` +
      ` L${P(0, 0.4)} L${P(-0.16, 0.4)} ${head(0)} L${P(-0.16, -0.06)} L${P(0, -0.06)} L${P(0, 0)} Z`;
  });
  const DIM = H + 0.2; // dimension line height
  const labelY = Y(DIM + 0.11);
</script>

<svg class="key" class:active viewBox="{X(-0.9)} {Y(0.8)} {X(1.98)} {X(1.06)}" role="img"
  aria-label={`Drawing of a Schlage key with bitting code ${code.join(' ')}, cut positions measured from the shoulder`}>
  <path class="outline" d={outline} pathLength="1" />

  <!-- Collar ridges, bow hole and keyway grooves. -->
  <g class="details">
    <path class="detail" d="M{X(-0.05)},{Y(0.36)} L{X(-0.05)},{Y(-0.02)} M{X(-0.1)},{Y(0.36)} L{X(-0.1)},{Y(-0.02)}" />
    <path class="detail" d={bevel} />
    <circle class="hole" cx={X(-0.66)} cy={Y(0.17)} r={X(0.08)} />
    <path class="detail" d="M{X(-0.02)},{Y(0.1)} L{X(0.97)},{Y(0.1)} M{X(-0.02)},{Y(0.2)} L{X(0.9)},{Y(0.2)}" />
  </g>

  <!-- Shoulder datum and cut positions. -->
  <path class="dim datum" d="M0,{Y(H + 0.06)} V{labelY} h-14" />
  <path class="dim" d="M{X(0)},{Y(DIM)} L{X(xs[xs.length - 1])},{Y(DIM)}" />
  {#each xs as x, i}
    <path class="leader" d="M{X(x)},{Y(DIM)} L{X(x)},{Y(root(code[i]))}" />
    <path class="dim" d="M{X(x)},{Y(DIM - 0.03)} L{X(x)},{Y(DIM + 0.03)}" />
    <text class="digit" x={X(x)} y={Y(DIM + 0.07)}>{code[i]}</text>
  {/each}
  <text class="label" x="-28" y={labelY} dominant-baseline="central" text-anchor="end">Shoulder</text>
</svg>

<style>
  .key { display: block; width: 100%; height: auto; overflow: visible; }
  .outline { fill: color-mix(in srgb, var(--brass) 16%, var(--paper)); stroke: var(--ink); stroke-width: 2.2; stroke-linejoin: round; }
  .hole { fill: var(--paper); stroke: var(--ink); stroke-width: 1.6; }
  .detail { fill: none; stroke: var(--ink-2); stroke-width: 1.2; opacity: 0.55; }
  .dim { fill: none; stroke: var(--ink-2); stroke-width: 1.2; }
  .datum { stroke: var(--ink); vector-effect: non-scaling-stroke; }
  .leader { stroke: var(--brass); stroke-width: 1.2; stroke-dasharray: 3 4; }
  .digit { font-family: var(--mono); font-size: 40px; font-weight: 600; fill: var(--ink); text-anchor: middle; }
  .label { font-family: var(--mono); font-size: 19px; font-weight: 500; fill: var(--muted); letter-spacing: 0.08em; }
  .active .outline { fill: color-mix(in srgb, var(--brass) 14%, var(--paper)); stroke: var(--brass-text); }

  @media (max-width: 600px) {
    .label { font-size: 34px; letter-spacing: 0; }
  }

  @media (prefers-reduced-motion: no-preference) {
    .outline { stroke-dasharray: 1; stroke-dashoffset: 1; animation: draw 1.6s cubic-bezier(0.6, 0, 0.2, 1) 0.15s forwards; fill-opacity: 0; }
    .leader, .digit, .details { opacity: 0; animation: appear 0.5s ease-out forwards; animation-delay: 1.3s; }
    @keyframes draw { 70% { fill-opacity: 0; } to { stroke-dashoffset: 0; fill-opacity: 1; } }
    @keyframes appear { to { opacity: 1; } }
  }
</style>
