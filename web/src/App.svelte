<script lang="ts">
  import { onMount, tick } from 'svelte';
  import { keepAwake } from './lib/awake';
  import { Decoder, type Failure, failureOf } from './lib/client';
  import { samePhoto } from './lib/samePhoto';
  import { CLONES, FAMILIES, againstEdge, altLimits, certainty, confidence, familyById, unlikeAny, type Decode } from './lib/decode';
  import type { PipelineResult } from './lib/infer.worker';
  import PhotoView from './lib/PhotoView.svelte';
  import GaugeStrip from './lib/GaugeStrip.svelte';
  import KeyDrawing from './lib/KeyDrawing.svelte';

  type Phase = 'empty' | 'working' | 'result' | 'nokey' | 'error' | 'fatal';
  const STAGES = [
    ['find', 'Finding key'],
    ['straighten', 'Straightening blade'],
    ['read', 'Reading cuts'],
    ['match', 'Matching specs'],
    ['others', 'Checking the rest of the photo'],
  ] as const;

  let decoder: Decoder;
  let decoderState = $state<'starting' | 'ready' | 'failed'>('starting');
  const modelsReady = $derived(decoderState === 'ready');
  let download = $state({ done: 0, total: 0, downloading: false, waiting: false });
  let backend = $state('');
  let phase = $state<Phase>('empty');
  let stage = $state('find');
  let matchPct = $state(0);
  let file = $state<Blob | null>(null);
  let fileUrl = $state('');
  // Results and readings are replaced whole and sent to the workers, which cannot take the proxies of deep state.
  let result = $state.raw<PipelineResult | null>(null);
  let readyAt = 0;
  const debug = typeof location !== 'undefined' && new URLSearchParams(location.search).has('debug');
  const debugLine = (r: PipelineResult) =>
    `${r.backend}, ${typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated ? 'threaded' : 'single thread'}, ` +
    `${navigator.hardwareConcurrency ?? '?'} cores, optimizer ${decoder.slow ? 'off' : 'on'} (${decoder.gain.toFixed(1)}) | models ${(readyAt / 1000).toFixed(1)}` +
    Object.entries(decoder.initTimings).map(([k, v]) => ` (${k} ${(v / 1000).toFixed(1)})`).join('') + ' | ' +
    Object.entries(r.timings).map(([k, v]) => (k === 'workers' ? `${v} workers` : `${k} ${(v / 1000).toFixed(1)}`)).join(' | ') +
    ` | total ${(Object.entries(r.timings).filter(([k]) => k !== 'workers' && !k.startsWith('decode.') && k !== 'stamp')
      .reduce((a, [, v]) => a + v, 0) / 1000).toFixed(1)} s`;

  let decodes = $state.raw<Decode[]>([]);
  let chosen = $state.raw<Decode | null>(null);
  let codes = $state<number[]>([]);
  let familyChoice = $state('auto');
  let selected = $state<number | null>(null);
  let evidence = $state<'photo' | 'gauge'>('photo');
  let selectedFrom = $state<'digit' | 'gauge'>('digit');
  let errorText = $state('');
  let failure = $state<Failure>('other');
  const cannotRun = $derived(failure === 'unsupported' || failure === 'outdated');
  let dragging = $state(false);
  let announce = $state('');

  type Shot = { file: Blob; url: string; result: PipelineResult };
  let shots = $state.raw<Shot[]>([]);
  let active = $state(0);
  let addingSide = $state(false);
  let readingSide = $state(false);
  let photoRequest = 0;
  let sideNote = $state('');

  const agree = $derived(
    shots.length === 2 && shots.every((s) => s.result.decodes.length) &&
      shots[0].result.decodes[0].family === shots[1].result.decodes[0].family &&
      shots[0].result.decodes[0].codes.join() === shots[1].result.decodes[0].codes.join(),
  );
  const comparisonNote = $derived.by(() => {
    if (shots.length !== 2) return '';
    return agree ? 'Both sides match.' : `The two sides don't match. Showing the ${active === 0 ? 'first' : 'second'} photo.`;
  });

  let cameraInput: HTMLInputElement;
  let libraryInput: HTMLInputElement;
  let infoDialog: HTMLDialogElement;
  let outcomeHeading = $state<HTMLElement | null>(null);

  const MB = (bytes: number) => Math.round(bytes / 1e6);
  const loaded = $derived(`${MB(download.done)} of ${MB(download.total)} MB`);
  const downloading = $derived(download.downloading && download.done < download.total);
  const startLabel = $derived(!downloading ? 'Starting decoder' : download.waiting ? 'No connection'
    : `Downloading model: ${MB(download.done)}/${MB(download.total)}\u00a0MB`);
  const fam = $derived(chosen ? familyById(chosen.family) : undefined);
  /** The crop the chosen reading was made on: types placed from the tip are read further along the blade. */
  const readOn = $derived(result && (fam?.stop === 'tip' && result.tail
    ? { ...result.tail, top: result.edges.tail!.top } : { M: result.M, crop: result.crop, top: result.edges.top }));
  const edited = $derived(chosen ? codes.some((c, i) => c !== chosen!.codes[i]) : false);
  // The test photos read in the app itself (docs/TRAINING.md, Evaluation).
  const RATES = { auto: 83, stamp: 98, high: 96, medium: 67, low: 38 };

  let pool = $state.raw<Decode[]>([]);
  const ranked = $derived(chosen ? [chosen, ...pool.filter((d) => d !== chosen)] : []);
  const shotTier = (s: Shot) => (unlikeAny(s.result.decodes[0]) ? 'low' : confidence(s.result.decodes));
  const agreementConfirms = $derived(agree && fam?.status === 'verified' && shots.every((s) => shotTier(s) !== 'low'));
  const confirmedBy = $derived.by((): 'stamp' | 'photos' | null => {
    if (!chosen || !result) return null;
    if (chosen.stamped) return 'stamp';
    if (agreementConfirms && chosen === shots[active]?.result.decodes[0]) return 'photos';
    return null;
  });
  const weakCuts: number[] = $derived(
    chosen && !confirmedBy ? chosen.margins.map((m: number, i: number) => (m < 0.002 ? i : -1)).filter((i: number) => i >= 0) : [],
  );
  const tier = $derived.by(() => {
    if (!chosen || !result || unknownType) return 'low';
    if (confirmedBy) return 'high';
    let t = confidence(ranked);
    if (t === 'high' && shots[active] && unlikeAny(shots[active].result.decodes[0])) t = 'medium'; // read as a type picked for it
    if (t === 'high' && shots.length === 2 && !agree && shotTier(shots[1 - active]) !== 'low') t = 'medium';
    return t === 'medium' ? 'likely' : t;
  });

  // Height of the blade in the photo's own pixels. Below about 60 px far fewer keys are read right.
  const bladePx = $derived(result ? 180 * Math.sqrt(Math.abs(result.M[0] * result.M[4] - result.M[1] * result.M[3])) : Infinity);
  const tooSmall = $derived(bladePx < 60);
  const tiltDeg = $derived(
    result?.edges.farOffset != null && fam ? (Math.atan(Math.abs(result.edges.farOffset) / fam.thick) * 180) / Math.PI : 0,
  );
  const tilted = $derived(Math.round(tiltDeg) > 18);
  // How blurred the cuts are to the reader. Above this fewer than half the keys are read right; coming closer cures small ones.
  const blurry = $derived(!tooSmall && (result?.edges.blur ?? 0) > 0.028);

  const flaw = $derived([tooSmall ? 'small' : '', tilted ? 'tilted' : '', blurry ? 'blurry' : ''].filter(Boolean).join(' and '));
  // A key that no type suits is one the app does not know, or the photo hides what it is: the reading is kept back until asked for.
  // Not if the photo of the other side shows the same key better.
  const unlike = (d: Decode) => unlikeAny(d) && !(agree && shots.some((s) => !unlikeAny(s.result.decodes[0])));
  const unknownType = $derived(chosen !== null && familyChoice === 'auto' && !confirmedBy && unlike(chosen));
  let showClosest = $state(false);
  const withheld = $derived(unknownType && !showClosest);

  const altDiff: number[] = $derived.by(() => {
    if (!chosen?.altCodes || !result || tier === 'high' || unknownType || chosen.altCodes.length !== chosen.codes.length) return [];
    if (!altLimits(ranked)) return [];
    return chosen.codes.map((c, i) => (c !== chosen!.altCodes![i] ? i : -1)).filter((i) => i >= 0);
  });
  const usingAlt = $derived(altDiff.length > 0 && codes.join() === chosen?.altCodes?.join());
  const twoReadings = $derived(altDiff.length > 0 && (!edited || usingAlt));
  const cure = $derived([tooSmall ? 'closer' : '', tooSmall && tilted ? 'and' : '', tilted || !flaw ? 'from straight above' : '', blurry || !flaw ? 'with the cuts in focus' : ''].filter(Boolean).join(' '));
  const retakeFirst = $derived(!confirmedBy && ((tier === 'low' && !twoReadings) || (flaw !== '' && tier !== 'high') || (chosen !== null && againstEdge(chosen))));
  const sideFirst = $derived((tier === 'likely' || twoReadings) && shots.length < 2 && !retakeFirst);
  /** The reading as it lies in the photo: the second one may lie elsewhere. */
  const drawn = $derived(usingAlt && chosen?.alt ? { ...chosen, ...chosen.alt, codes: chosen.altCodes! } : chosen!);
  const otherReading = $derived(chosen ? (usingAlt ? chosen.codes : (chosen.altCodes ?? [])) : []);

  function switchReading() {
    if (!chosen?.altCodes) return;
    codes = [...otherReading];
    announce = `Code set to ${codes.join(' ')}. Cut${altDiff.length > 1 ? 's' : ''} ${cutList(altDiff)} changed.`;
  }

  const BRANDS: [string, typeof FAMILIES][] = [...new Set(FAMILIES.map((f) => f.brand))]
    .map((b) => [b, FAMILIES.filter((f) => f.brand === b)]);
  const MAKERS = new Intl.ListFormat('en').format(BRANDS.filter(([b, types]) => b !== 'National' && types.some((f) => !CLONES.includes(f.id))).map(([b]) => (b === 'American' ? 'American Lock' : b)));
  const alternatives = $derived(decodes.filter((d) => d.family !== chosen?.family).slice(0, 3));
  const isTouch = typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches;
  let isNarrow = $state(typeof matchMedia !== 'undefined' && matchMedia('(max-width: 860px)').matches);
  if (typeof matchMedia !== 'undefined') matchMedia('(max-width: 860px)').addEventListener('change', (e) => (isNarrow = e.matches));

  const workingLabel = $derived.by(() => {
    if (!modelsReady) return startLabel;
    const label = STAGES.find((s) => s[0] === stage)?.[1] ?? 'Reading key';
    return `${label}…`;
  });

  /** How full the bar is. A download has it to itself, and it starts over for the reading. */
  const workingPct = $derived.by(() => {
    if (!modelsReady) return Math.max(5, downloading ? Math.round((download.done / download.total) * 100) : 0);
    const idx = STAGES.findIndex((s) => s[0] === stage);
    if (idx < 0) return 40;
    if (stage === 'match') return 70 + Math.round(matchPct * 0.2);
    if (stage === 'others') return 95;
    return 40 + idx * 10;
  });

  const outcomeText = () => (withheld ? 'Key type not recognized'
    : `${familyById(chosen!.family)?.name}, code ${codes.join(' ')}, ${(twoReadings ? 'Two readings fit' : verdictText()).toLowerCase()}`);

  function verdictText() {
    if (confirmedBy === 'stamp') return 'Matches stamp';
    if (confirmedBy === 'photos') return 'Confirmed (both sides)';
    return tier === 'high' ? 'Likely' : tier === 'likely' ? 'Uncertain' : 'Rough estimate';
  }

  function reasonText() {
    const weak = weakCuts.length ? `cut${weakCuts.length > 1 ? 's' : ''} ${cutList(weakCuts)}` : '';
    if (agree && !edited && chosen === shots[active]?.result.decodes[0]) {
      return shots.some((s) => shotTier(s) === 'low') ? 'Both sides match, though one photo was a rough read.' : 'Both sides match.';
    }
    if (chosen && againstEdge(chosen)) return `This code comes from the stamp on the key, but it doesn't match the cuts in the photo. Retake the photo ${cure} to check.`;
    if (unknownType && !flaw) return 'No supported key type fits these cuts.';
    const why = flaw ? `The key is ${flaw} in this photo. ` : '';
    if (tier === 'low' && !twoReadings) return `${why}${weak ? `Check ${weak}, or retake the photo` : 'Retake the photo'} ${cure}.`;
    const doubt = why && `${why}Try retaking the photo ${cure}.`;
    if (twoReadings) return doubt;
    const check = weak || tier === 'likely' ? `Check ${weak || 'the cuts'} on the cut gauge.` : '';
    return `${check} ${doubt}`.trim();
  }

  // The tests say nothing about a guess, and little about a type that is hardly tested.
  const rateRow = $derived(phase !== 'result' || unknownType || fam?.status !== 'verified' || confirmedBy === 'photos' || (edited && !usingAlt) ? null : confirmedBy ?? (twoReadings ? 'likely' : tier));

  function cutList(idx: number[]) {
    const n = idx.map((i) => i + 1);
    return n.length === 1 ? `${n[0]}` : `${n.slice(0, -1).join(', ')} and ${n[n.length - 1]}`;
  }

  $effect(() => keepAwake(decoderState === 'starting' ? !download.waiting : phase === 'working' || rereading || readingSide || picking));

  // The browser's JavaScript optimizer is off, and the reading takes long enough to notice.
  let slowBrowser = $state(false);
  let takesLong = $state(false);
  $effect(() => {
    if (phase !== 'working') { takesLong = false; return; }
    const timer = setTimeout(() => (takesLong = true), 8000);
    return () => clearTimeout(timer);
  });

  // A phone short of memory closes the page while its camera is open: the photo is lost, and the page starts over.
  const CAMERA_OPEN = 'camera-open';
  let photoLost = $state(false);
  function cameraOpen(open: boolean) {
    try { if (open) sessionStorage.setItem(CAMERA_OPEN, '1'); else sessionStorage.removeItem(CAMERA_OPEN); } catch { /* no storage, no note */ }
  }

  let leftPage = $state(false); // the page was in the background while the photo was read
  let lastFailure: unknown;
  let failures = 0; // of the decoder, without a photo read in between
  /** What the page says of a failure: that the decoder did not start, or that this photo could not be read. */
  function fail(e: any) {
    errorText = String(e?.message ?? e);
    failure = failureOf(e);
    if (e !== lastFailure && failure !== 'photo' && failure !== 'download') failures++;
    lastFailure = e;
    phase = decoderState === 'failed' && failure !== 'photo' ? 'fatal' : 'error';
  }

  /** Once more what failed: the decoder's download goes on where it stopped, and a photo is read again. If that fails too, the
   * page may be older than the site's files, and is loaded afresh. */
  function retry() {
    if (failure === 'gone' || (failures > 1 && failure !== 'download')) return location.reload();
    if (file) return start(file);
    phase = 'empty';
    decoder.load().catch(fail);
  }

  onMount(() => {
    decoder = new Decoder();
    decoder.on((m) => {
      if (m.type === 'state') {
        decoderState = m.state;
        if (m.state === 'ready') { backend = m.backend; readyAt = performance.now(); }
      }
      if (m.type === 'progress') download = m;
      if (m.type === 'gain') slowBrowser = m.slow;
      if (m.type === 'stage') { stage = m.name; announce = STAGES.find((x) => x[0] === m.name)?.[1] ?? ''; }
      if (m.type === 'matchProgress') matchPct = Math.round(m.p * 100);
    });
    decoder.ready.catch(fail);
    const onPaste = (e: ClipboardEvent) => {
      const f = [...(e.clipboardData?.files ?? [])].find((x) => x.type.startsWith('image/'));
      if (f) start(f);
    };
    window.addEventListener('paste', onPaste);
    const onLine = () => { if (phase === 'fatal' && failure === 'download') retry(); };
    window.addEventListener('online', onLine);
    try { photoLost = sessionStorage.getItem(CAMERA_OPEN) !== null; } catch { /* no storage, no note */ }
    cameraOpen(false);
    const onSwitch = () => { if (document.visibilityState === 'visible') cameraOpen(false); else leftPage = true; };
    document.addEventListener('visibilitychange', onSwitch);
    return () => {
      photoRequest++;
      releasePhotos();
      window.removeEventListener('paste', onPaste);
      window.removeEventListener('online', onLine);
      document.removeEventListener('visibilitychange', onSwitch);
    };
  });

  function releasePhotos() {
    for (const url of new Set([fileUrl, ...shots.map((s) => s.url)])) {
      if (url) URL.revokeObjectURL(url);
    }
  }

  function reset() {
    if (phase === 'working' || phase === 'fatal') return;
    photoRequest++;
    stopReread();
    readingSide = false;
    picking = false;
    releasePhotos();
    shots = [];
    active = 0;
    file = null;
    fileUrl = '';
    result = null;
    chosen = null;
    selected = null;
    sideNote = '';
    undoType = null;
    phase = 'empty';
  }

  async function focusOutcome() {
    await tick();
    outcomeHeading?.focus();
  }

  async function start(f: Blob) {
    if (addingSide) return addSide(f);
    const request = ++photoRequest;
    releasePhotos();
    shots = [];
    active = 0;
    stopReread();
    readingSide = false;
    sideNote = '';
    undoType = null;
    picking = false;
    pickNote = '';
    file = f;
    fileUrl = URL.createObjectURL(f);
    phase = 'working';
    leftPage = false;
    stage = 'find';
    matchPct = 0;
    result = null;
    chosen = null;
    selected = null;
    evidence = 'photo';
    familyChoice = 'auto';
    announce = 'Reading your key';
    try {
      const r = await decoder.run(f);
      if (request !== photoRequest) return;
      failures = 0;
      result = r;
      decodes = r.decodes;
      if (decodes.length) shots = [{ file: f, url: fileUrl, result: r }];
      if (!decodes.length) {
        phase = 'nokey';
        failure = 'other';
        announce = 'No readable key in this photo';
      } else {
        choose(decodes[0]);
        pool = decodes;
        phase = 'result';
        announce = outcomeText();
      }
    } catch (e) {
      if (request !== photoRequest) return;
      fail(e);
    }
    focusOutcome();
  }

  function show(i: number) {
    active = i;
    file = shots[i].file;
    fileUrl = shots[i].url;
    result = shots[i].result;
    decodes = shots[i].result.decodes;
    familyChoice = 'auto';
    undoType = null;
    choose(decodes[0]);
    pool = decodes;
  }

  async function addSide(f: Blob) {
    addingSide = false;
    if (shots.length !== 1 || readingSide) return;
    const request = photoRequest;
    readingSide = true;
    sideNote = 'Reading other side…';
    announce = sideNote;
    try {
      const duplicate = await samePhoto(shots[0].file, f);
      if (request !== photoRequest) return;
      if (duplicate) {
        sideNote = "That's the same photo. Pick a photo of the other side.";
        announce = sideNote;
        return;
      }
      const r = await decoder.run(f);
      if (request !== photoRequest) return;
      if (!r.decodes.length) {
        sideNote = 'No key found in the second photo.';
        announce = sideNote;
        return;
      }
      shots = [...shots, { file: f, url: URL.createObjectURL(f), result: r }];
      const [first, second] = shots.map(({ result: { decodes: d } }) => certainty(d) - (unlikeAny(d[0]) ? 1 : 0)), best = first >= second ? 0 : 1;
      if (!edited && !rereading && familyChoice === 'auto' && selected === null) show(best);
      sideNote = '';
      announce = agree ? `${comparisonNote} Showing the ${active === 0 ? 'first' : 'second'} photo.` : comparisonNote;
    } catch (e: any) {
      if (request !== photoRequest) return;
      sideNote = `Could not process second photo. ${e.message ?? e}`;
      announce = sideNote;
    } finally {
      if (request === photoRequest) readingSide = false;
    }
  }

  function otherSide() {
    addingSide = true;
    isTouch ? takePhoto() : chooseFile();
  }

  function choose(d: Decode) {
    chosen = d;
    codes = [...d.codes];
    selected = null;
    misfit = '';
    showClosest = false;
  }

  let undoType = $state.raw<{ family: string; decode: Decode; codes: number[]; pool: Decode[]; result: PipelineResult; closest: boolean } | null>(null);
  let familyReq = 0;
  let rereading = $state(false);
  let rereadingAs = $state('');  // shown once a reading takes long enough to notice
  let misfit = $state('');
  async function onFamily(menu: HTMLSelectElement) {
    const id = menu.value;
    if (!result || !chosen) return;
    stopReread();
    const req = familyReq;
    const forResult = result;
    const prev = { family: familyChoice, decode: chosen, codes: [...codes], pool, result, closest: showClosest };
    let next = shots[active].result;
    if (id !== 'auto') {
      const want = id.startsWith('brand:') ? FAMILIES.filter((f) => f.brand === id.slice(6)).map((f) => f.id) : id;
      rereading = true;
      leftPage = false;
      const late = setTimeout(() => { if (req === familyReq) announce = `Reading as ${rereadingAs = typeName(id)}`; }, 250);
      try {
        next = await decoder.redecode(next, want);
      } catch (err) {
        if (req !== familyReq || result !== forResult) return;
        fail(err);
        announce = 'The decoder could not finish processing this photo';
        await focusOutcome();
        return;
      } finally {
        clearTimeout(late);
        if (req === familyReq) { rereading = false; rereadingAs = ''; }
      }
    }
    if (req !== familyReq || result !== forResult) return;
    const [first] = next.decodes;
    if (!first) {
      menu.value = familyChoice;
      announce = misfit = `${typeName(id)} does not fit this blade.`;
      return;
    }
    familyChoice = id;
    undoType = edited && !usingAlt ? prev : null;
    result = next;
    choose(first);
    showClosest = id === 'auto'; // the menu names it
    pool = next.decodes;
    announce = outcomeText();
  }

  const typeName = (id: string) => (id.startsWith('brand:') ? id.slice(6) : familyById(id)?.name ?? 'This type');

  /** Forget a reading as another type that is still under way. */
  function stopReread() {
    familyReq++;
    rereading = false;
    rereadingAs = '';
    misfit = '';
  }

  function undoTypeChange() {
    if (!undoType) return;
    stopReread();
    familyChoice = undoType.family;
    chosen = undoType.decode;
    codes = undoType.codes;
    pool = undoType.pool;
    result = undoType.result;
    showClosest = undoType.closest;
    undoType = null;
  }

  function step(i: number, dir: number) {
    if (!fam) return;
    const j = fam.codes.indexOf(codes[i]) + dir;
    if (j < 0 || j >= fam.codes.length) return;
    codes[i] = fam.codes[j];
    announce = `Cut ${i + 1} set to ${codes[i]}`;
  }

  function onDigitKey(e: KeyboardEvent, i: number) {
    if (e.key === 'ArrowUp') { step(i, -1); e.preventDefault(); }
    if (e.key === 'ArrowDown') { step(i, 1); e.preventDefault(); }
  }

  const codeText = (cs: number[]) => cs.join(cs.some((c) => c > 9) ? ' ' : '');

  let copied = $state(false);
  async function copy() {
    await navigator.clipboard.writeText(codeText(codes));
    copied = true;
    announce = 'Code copied';
    setTimeout(() => (copied = false), 1600);
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    dragging = false;
    const f = [...(e.dataTransfer?.files ?? [])].find((x) => x.type.startsWith('image/'));
    if (f) start(f);
  }

  function pickFile(e: Event) {
    const el = e.currentTarget as HTMLInputElement;
    const f = el.files?.[0];
    if (f) start(f);
    else addingSide = false;
    el.value = '';
  }

  async function doneEditing() {
    const i = selected;
    selected = null;
    await tick();
    if (i !== null) (document.querySelectorAll('.cut')[i] as HTMLElement | undefined)?.focus();
  }

  let picking = $state(false);
  let pickNote = $state('');
  async function pickKey(x: number, y: number) {
    if (!result || picking) return;
    const shot = shots[active];
    if (!shot) return;
    const [, sb, bt] = result.landmarks;
    const blade = Math.hypot(bt[0] - sb[0], bt[1] - sb[1]);
    const sigma = Math.max(0.55 * blade, 0.06 * Math.min(result.width, result.height));
    const request = ++photoRequest;
    readingSide = false;  // a second photo still being read is dropped
    sideNote = '';
    picking = true;
    pickNote = '';
    announce = 'Reading the key you picked';
    try {
      const r = await decoder.run(shot.file, undefined, { x, y, sigma });
      if (request !== photoRequest) return;
      if (!r.decodes.length) {
        pickNote = `No key found there. ${isTouch ? 'Tap' : 'Click'} the middle of a blade.`;
        announce = pickNote;
        return;
      }
      stopReread();
      for (const s of shots) if (s !== shot) URL.revokeObjectURL(s.url);
      shots = [{ file: shot.file, url: shot.url, result: r }];
      active = 0;
      file = shot.file;
      fileUrl = shot.url;
      result = r;
      decodes = r.decodes;
      familyChoice = 'auto';
      undoType = null;
      sideNote = '';
      choose(decodes[0]);
      pool = decodes;
      announce = outcomeText();
      pickNote = 'Switched to that key.';
      focusOutcome();
    } catch (e: any) {
      if (request !== photoRequest) return;
      pickNote = `Could not read that key. ${e.message ?? e}`;
      announce = pickNote;
    } finally {
      if (request === photoRequest) picking = false;
    }
  }

  function takePhoto() { photoLost = false; cameraOpen(true); cameraInput.click(); }
  function chooseFile() { libraryInput.click(); }
</script>

{#snippet sides()}
  {#if shots.length < 2 && confirmedBy !== 'stamp' && (tier !== 'low' || twoReadings)}
    <div class="sides" class:first={sideFirst}>
      <button class="wide {sideFirst ? 'primary' : 'secondary'}" onclick={otherSide} disabled={readingSide}>
        {readingSide ? 'Reading other side…' : 'Add a photo of the other side'}
      </button>
      {#if sideNote && !readingSide}<p class="fine">{sideNote}</p>{/if}
    </div>
  {/if}
{/snippet}

{#snippet stepper()}
  {#if selected !== null && fam}
    <div class="stepper" role="group" aria-label={`Adjust cut ${selected + 1}`}>
      <span class="stepper-label">Cut {selected + 1}</span>
      <button class="step" onclick={() => step(selected!, -1)} disabled={codes[selected] === fam.codes[0]}>Shallower</button>
      <button class="step" onclick={() => step(selected!, 1)} disabled={codes[selected] === fam.codes[fam.codes.length - 1]}>Deeper</button>
      <button class="step ghost" onclick={doneEditing}>Done</button>
    </div>
  {/if}
{/snippet}

<svelte:window
  ondragover={(e) => { e.preventDefault(); dragging = true; }}
  ondragleave={(e) => { if (!e.relatedTarget) dragging = false; }}
  ondrop={onDrop}
/>

<input bind:this={cameraInput} class="visually-hidden" type="file" accept="image/*" capture="environment" onchange={pickFile} oncancel={() => addingSide = false} tabindex="-1" aria-hidden="true" />
<input bind:this={libraryInput} class="visually-hidden" type="file" accept="image/*" onchange={pickFile} oncancel={() => addingSide = false} tabindex="-1" aria-hidden="true" />
<p class="visually-hidden" role="status" aria-live="polite">{announce}</p>

<header class="masthead">
  <div class="inner">
    <button class="brand" onclick={reset} disabled={phase === 'empty' || phase === 'working' || phase === 'fatal'}>
      <svg viewBox="0 0 34 16" width="34" height="16" aria-hidden="true">
        <path d="M2.5 2 H9 L11 5 H13 L15 8 L17.5 5.5 L20 8.5 L22.5 5 L25 8 L27.5 5.5 L31.5 9.5 L29.5 12 H11 L9 14 H2.5 A1.5 1.5 0 0 1 1 12.5 V3.5 A1.5 1.5 0 0 1 2.5 2 Z"
          fill="none" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" />
        <circle cx="5" cy="8" r="1.6" fill="currentColor" />
      </svg>
      <span>LockDecoder</span>
    </button>
    <p class="status" data-ready={modelsReady}>
      {#if decoderState === 'starting' && phase !== 'working'}
        {startLabel}
      {/if}
    </p>
  </div>
</header>

<main>
  {#if phase === 'empty'}
    <section class="intake" class:dragging>
      <div class="intro">
        <h1>Decode a key from a photo</h1>
        <p class="fine">Only decode your own keys. By adding a photo, you confirm the key is yours.</p>
      </div>
      <div class="action">
        {#if photoLost}
          <p class="note warn-text">The page reloaded while the camera was open, so the photo was lost. Take it in your camera app first, then choose it from your library.</p>
          <button class="primary big" onclick={chooseFile}>Choose from library</button>
          <button class="secondary big" onclick={takePhoto}>Take a photo</button>
        {:else if isTouch}
          <button class="primary big" onclick={takePhoto}>Take a photo</button>
          <button class="secondary big" onclick={chooseFile}>Choose from library</button>
        {:else}
          <button class="primary big" onclick={chooseFile}>{dragging ? 'Drop to decode' : 'Choose a photo'}</button>
        {/if}
        <p class="fine">{isTouch ? 'Runs in your browser.' : 'Or drop or paste a photo. Runs in your browser.'}</p>
      </div>
      <div class="plate">
        <KeyDrawing active={dragging} />
      </div>
    </section>
  {:else if phase === 'working'}
    <section class="working" aria-busy="true">
      {#if fileUrl}<img src={fileUrl} alt="" class="working-photo" />{/if}
      <div class="working-status">
        <p class="working-label">{workingLabel}</p>
        {#key downloading}<div class="bar"><div class="bar-fill" style:width={`${workingPct}%`}></div></div>{/key}
        {#if !modelsReady && downloading}
          <p class="fine">{download.waiting ? 'Paused until you are back online.' : 'One-time download, cached in your browser for next time.'}</p>
        {:else if slowBrowser && takesLong}
          <p class="fine">Decoding is slower because JavaScript optimization is turned off in your browser.</p>
        {/if}
      </div>
    </section>
  {:else if phase === 'nokey' || phase === 'error'}
    <section class="problem">
      <div>
        <h1 tabindex="-1" bind:this={outcomeHeading}>{phase === 'nokey' ? 'No key found' : failure === 'photo' ? 'Could not open this file' : 'Could not decode this photo'}</h1>
        <p class="lede small">
          {#if phase === 'nokey'}
            Make sure the key is flat, fills most of the frame, and nothing is covering the blade. Car and double-sided keys aren't supported.
          {:else if failure === 'photo'}
            Choose a JPEG or PNG photo.
          {:else if failure === 'stopped' && leftPage}
            The browser paused decoding in the background. Keep this tab open until it finishes.
          {:else if failure === 'stopped'}
            Try again, or close a few other tabs if memory is low.
          {:else}
            Something went wrong while decoding this photo.
          {/if}
        </p>
        {#if phase === 'error' && failure !== 'photo'}<details class="fine"><summary>Details</summary>{errorText}</details>{/if}
        <div class="actions">
          {#if phase === 'error' && failure !== 'photo'}
            <button class="primary" onclick={retry}>Try again</button>
            <button class="secondary" onclick={isTouch ? takePhoto : chooseFile}>{isTouch ? 'Take another photo' : 'Choose another photo'}</button>
          {:else if isTouch && phase === 'error'}
            <button class="primary" onclick={chooseFile}>Choose from library</button>
            <button class="secondary" onclick={takePhoto}>Take a photo</button>
          {:else if isTouch}
            <button class="primary" onclick={takePhoto}>Take another photo</button>
            <button class="secondary" onclick={chooseFile}>Choose from library</button>
          {:else}
            <button class="primary" onclick={chooseFile}>Choose another photo</button>
          {/if}
        </div>
      </div>
      {#if fileUrl && failure !== 'photo'}<figure class="submitted"><img src={fileUrl} alt="Submitted key" class="thumb" /></figure>{/if}
    </section>
  {:else if phase === 'fatal'}
    <section class="problem">
      <div>
        {#if failure === 'download'}
          <h1>Download interrupted</h1>
          <p class="lede small">{loaded} downloaded so far. Check your connection.</p>
        {:else if failure === 'gone'}
          <h1>The site was updated</h1>
          <p class="lede small">Reload the page to load the current version.</p>
        {:else if failure === 'unsupported'}
          <h1>WebAssembly is disabled</h1>
          <p class="lede small">This app needs WebAssembly to run. If you're using Lockdown Mode or a script blocker, allow WebAssembly for this site.</p>
        {:else if failure === 'outdated'}
          <h1>This browser is too old</h1>
          <p class="lede small">Update it, or open this page on a newer device.</p>
        {:else}
          <h1>Decoder failed to start</h1>
          <p class="lede small">Try again, or close a few other tabs if memory is low.</p>
          <details class="fine"><summary>Details</summary>{errorText}</details>
        {/if}
        {#if !cannotRun}
          <div class="actions"><button class="primary" onclick={retry}>{failure === 'download' ? 'Resume download' : failure === 'gone' ? 'Reload' : 'Try again'}</button></div>
        {/if}
      </div>
      {#if fileUrl && failure !== 'gone' && !cannotRun}<figure class="submitted"><img src={fileUrl} alt="Submitted key" class="thumb" /></figure>{/if}
    </section>
  {:else if phase === 'result' && result && chosen && file}
    <section class="result" aria-busy={rereading}>
      <div class="readout">
        {#if withheld}
          <h1 class="unread" tabindex="-1" bind:this={outcomeHeading} aria-describedby="why">Key type not recognized</h1>
          <p class="lede small" id="why">{flaw ? `The key is ${flaw} in this photo. Retake the photo ${cure}, or pick the key type below.` : 'If you know the key type, pick it below.'} If it isn't listed, this key isn't supported.</p>
        {/if}
        <div class="kind">
          <select id="family" aria-label="Key type" value={familyChoice} onchange={(e) => onFamily(e.currentTarget as HTMLSelectElement)}>
            <option value="auto">{withheld ? 'Choose a key type' : `${familyById(decodes[0].family)?.name} (${unlike(decodes[0]) ? 'closest' : 'Auto'})`}</option>
            {#if alternatives.length && familyChoice === 'auto' && !withheld}
              <optgroup label="Other close matches">
                {#each alternatives as a}
                  <option value={a.family}>{familyById(a.family)?.name}</option>
                {/each}
              </optgroup>
            {/if}
            {#each BRANDS as [brand, types]}
              <optgroup label={brand}>
                {#if types.length > 1}<option value={`brand:${brand}`}>Any {brand}</option>{/if}
                {#each types as f}
                  <option value={f.id}>{f.name}{f.status !== 'verified' && familyChoice !== f.id ? ' (provisional)' : ''}</option>
                {/each}
              </optgroup>
            {/each}
          </select>
          {#if undoType}
            <p class="fine">Edits replaced. <button class="link" onclick={undoTypeChange}>Undo</button></p>
          {/if}
          {#if fam && fam.status !== 'verified' && !withheld}
            <p class="fine" id="less-tested">This key type is less tested, so cut depths may be off by 1.</p>
          {/if}
        </div>

        {#if withheld}
          {#if rereadingAs}<p class="note">Reading as {rereadingAs}…</p>{:else if misfit}<p class="note warn-text">{misfit}</p>{/if}
        {:else}
        <h1 class="verdict {rereadingAs ? 'high' : confirmedBy ? (edited ? '' : 'confirmed') : tier}" tabindex="-1" bind:this={outcomeHeading}
          aria-describedby="less-tested comparison reason">
          {#if rereadingAs}Reading as {rereadingAs}…{:else if twoReadings}Two readings fit{:else if edited}Edited{confirmedBy ? '' : ` (${verdictText().toLowerCase()})`}{:else}{verdictText()}{/if}
        </h1>

        <div class="code {tier}" role="group" aria-label="Bitting code, cut 1 nearest the head">
          {#each codes as c, i}
            <button
              class="cut"
              class:weak={weakCuts.includes(i)}
              class:changed={c !== chosen.codes[i] && !usingAlt}
              class:differs={twoReadings && altDiff.includes(i)}
              class:sel={selected === i}
              disabled={rereading}
              role="spinbutton"
              aria-valuenow={c}
              aria-valuemin={fam?.codes[0]}
              aria-valuemax={fam?.codes[fam.codes.length - 1]}
              aria-label={`Cut ${i + 1}${weakCuts.includes(i) || (twoReadings && altDiff.includes(i)) ? ', check this cut' : ''}${c !== chosen.codes[i] && !usingAlt ? ', edited' : ''}`}
              onclick={() => { selected = selected === i ? null : i; selectedFrom = 'digit'; if (selected !== null) evidence = 'gauge'; }}
              onkeydown={(e) => onDigitKey(e, i)}
            >
              <span class="pos">{i + 1}</span>
              <span class="digit">{c}</span>
            </button>
          {/each}
        </div>

        {#if twoReadings}
          <button class="alt-reading" onclick={switchReading} disabled={rereading}
            aria-label={`Switch to ${codeText(otherReading)}, which changes cut${altDiff.length > 1 ? 's' : ''} ${cutList(altDiff)}`}>
            <span class="or">{usingAlt ? 'more likely' : 'less likely'}</span>
            {#each otherReading as c, i}<span class="d" class:differs={altDiff.includes(i)}>{c}</span>{/each}
            <span class="use">Use</span>
          </button>
        {/if}

        <div class="editrow">
          {#if selected !== null && fam && !(isNarrow && selectedFrom === 'gauge')}
            {@render stepper()}
          {:else if edited}
            <p class="note">Edited. <button class="link" onclick={() => (codes = [...chosen!.codes])}>Restore</button></p>
          {/if}
        </div>

        <div class="facts">
          {#if shots.length === 2 && !agree}<p class="note" id="comparison">{comparisonNote}</p>{/if}
          {#if !confirmedBy && reasonText()}<p class="note" id="reason">{reasonText()}</p>{/if}
          {#if misfit}<p class="note warn-text">{misfit}</p>{/if}
        </div>
        {/if}
      </div>

      <div class="controls">
        {#if sideFirst}{@render sides()}{/if}
        <div class="actions">
          {#if withheld}
            <button class={flaw ? 'primary' : 'secondary'} onclick={isTouch ? takePhoto : chooseFile}>{!flaw ? 'New photo' : tooSmall ? 'Retake closer' : 'Retake photo'}</button>
            <button class="secondary" onclick={() => { showClosest = true; announce = outcomeText(); focusOutcome(); }}>Closest match</button>
          {:else if retakeFirst}
            <button class="primary" onclick={isTouch ? takePhoto : chooseFile}>{tooSmall ? 'Retake closer' : unknownType && !flaw && !againstEdge(chosen) ? 'New photo' : 'Retake photo'}</button>
            <button class="secondary" onclick={copy} disabled={rereading}>{copied ? 'Copied' : edited && !usingAlt ? 'Copy edited' : 'Copy code'}</button>
          {:else}
            <button class={sideFirst ? 'secondary' : 'primary'} onclick={copy} disabled={rereading}>{copied ? 'Copied' : edited && !usingAlt ? 'Copy edited' : 'Copy code'}</button>
            <button class="secondary" onclick={isTouch ? takePhoto : chooseFile}>New photo</button>
          {/if}
        </div>
        {#if isTouch}<p class="note lib"><button class="link" onclick={chooseFile}>Choose from library</button></p>{/if}
        {#if !sideFirst}{@render sides()}{/if}
      </div>

      <div class="evidence">
        {#if !withheld || shots.length === 2}
          <div class="tabs">
            {#if !withheld}
              <div class="switch" role="group" aria-label="Evidence view">
                <button aria-pressed={evidence === 'photo'} class:on={evidence === 'photo'} onclick={() => (evidence = 'photo')}>Photo</button>
                <button aria-pressed={evidence === 'gauge'} class:on={evidence === 'gauge'} onclick={() => (evidence = 'gauge')}>Cut gauge</button>
              </div>
            {/if}
            {#if shots.length === 2}
              <div class="switch shots" role="group" aria-label="Which photo">
                {#each shots as s, i}
                  <button aria-pressed={active === i} class:on={active === i} onclick={() => show(i)}>
                    <img src={s.url} alt="" /> Side {i + 1}
                  </button>
                {/each}
              </div>
            {/if}
          </div>
        {/if}

        {#if evidence === 'photo' || withheld}
          {#key file}
            <PhotoView {file} M={readOn!.M} top={readOn!.top} decode={drawn} plain={withheld} {codes} width={result.width} height={result.height} {selected} weak={weakCuts}
              onpick={pickKey} {picking} {pickNote} />
          {/key}
        {:else}
          {#key result}<GaugeStrip crop={readOn!.crop} top={readOn!.top} decode={drawn} {codes} {selected} weak={weakCuts}
            onselect={(i: number) => { selected = i; selectedFrom = 'gauge'; }}
            onpick={(i: number, c: number) => { codes[i] = c; announce = `Cut ${i + 1} set to ${c}`; }} />{/key}
          {#if isNarrow && selectedFrom === 'gauge'}<div class="below-gauge">{@render stepper()}</div>{/if}
        {/if}
      </div>
    </section>
  {/if}

  {#if debug && result}
    <p class="debug">{debugLine(result)}</p>
  {/if}
</main>

{#if phase !== 'working'}
<footer>
  <div class="inner">
    {#if phase !== 'empty'}<span>Runs locally · Door, padlock &amp; mailbox keys only</span>{/if}
    <span class="footer-links">
      <button class="link" onclick={() => infoDialog.showModal()}>Supported keys &amp; accuracy</button>
      <a href="https://github.com/Adamkadaban/LockDecoder" target="_blank" rel="noopener">GitHub</a>
    </span>
  </div>
</footer>
{/if}

<dialog bind:this={infoDialog} class="info-dialog" onclick={(e) => { if (e.target === infoDialog) infoDialog.close(); }}>
  <div class="dialog-head">
    <h2>Supported keys &amp; accuracy</h2>
    <button class="close" onclick={() => infoDialog.close()} aria-label="Close">✕</button>
  </div>
  <div class="dialog-body">
    <p>Supports single-sided door and padlock keys from {MAKERS}, plus National 1646 mailbox keys. Car keys and double-sided keys aren't supported.</p>

    <h3>Accuracy (every cut right)</h3>
    <dl class="rates">
      <dt class:current={rateRow === 'stamp'}>Matches stamp <span>(same as the code stamped on the key)</span></dt><dd class:current={rateRow === 'stamp'}>{RATES.stamp}%</dd>
      <dt class:current={rateRow === 'high'}>Likely</dt><dd class:current={rateRow === 'high'}>{RATES.high}%</dd>
      <dt class:current={rateRow === 'likely'}>Uncertain or Two readings fit</dt><dd class:current={rateRow === 'likely'}>{RATES.medium}%</dd>
      <dt class:current={rateRow === 'low'}>Rough estimate</dt><dd class:current={rateRow === 'low'}>{RATES.low}%</dd>
      <dt class="all">Overall</dt><dd class="all">{RATES.auto}%</dd>
    </dl>
    <p class="muted">Only decode keys you own.</p>
  </div>
</dialog>

<style>
  .inner { max-width: 1180px; margin: 0 auto; padding: 0 clamp(1rem, 4vw, 2.5rem); }
  .masthead .inner { display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; padding-top: 1rem; padding-bottom: 1rem; position: relative; }
  .masthead .inner::after, footer .inner::before { content: ''; position: absolute; left: clamp(1rem, 4vw, 2.5rem); right: clamp(1rem, 4vw, 2.5rem); border-top: 1px solid var(--rule); }
  .masthead .inner::after { bottom: 0; }
  footer .inner::before { top: 0; }
  .brand { display: inline-flex; align-items: center; gap: 0.6rem; background: none; border: 0; padding: 0; font-weight: 640; letter-spacing: -0.01em; font-size: 1.05rem; color: var(--ink); }
  .brand:disabled { cursor: default; }
  .brand svg { color: var(--ink); }
  .status { margin: 0; font-family: var(--mono); font-size: 0.75rem; letter-spacing: 0.04em; text-align: right; color: var(--muted); }
  @media (max-width: 430px) { .status { font-family: inherit; letter-spacing: 0; line-height: 1.05; font-variant-numeric: tabular-nums; } }

  .debug { margin: 2rem 0 0; font-family: var(--mono); font-size: 0.75rem; color: var(--muted); overflow-wrap: anywhere; }
  main { flex: 1; width: 100%; max-width: 1180px; margin: 0 auto; padding: 1.5rem clamp(1rem, 4vw, 2.5rem) 3rem; display: flex; flex-direction: column; }
  h1 { font-size: clamp(1.75rem, 3.6vw, 2.5rem); line-height: 1.12; letter-spacing: -0.02em; margin: 0 0 0.7rem; font-weight: 680; text-wrap: balance; }
  .problem h1, .unread { font-size: 1.7rem; }
  h1:focus { outline: none; }
  .lede { font-size: 1.05rem; color: var(--ink-2); max-width: 44ch; margin: 0 0 1.4rem; }
  .lede.small { font-size: 0.98rem; }
  .fine { font-size: 0.85rem; color: var(--muted); max-width: 62ch; margin: 0.35rem 0 0; }

  /* Empty state: open layout with animated key drawing */
  .intake { display: grid; grid-template-columns: minmax(0, 1.25fr) minmax(260px, 0.75fr); grid-template-areas: 'intro action' 'plate plate';
    gap: 0 4rem; align-items: end; padding-top: clamp(1rem, 4vh, 2.5rem); }
  .intro { grid-area: intro; }
  .intro .fine { font-size: 1rem; color: var(--ink); text-wrap: balance; }
  .intake h1 { font-size: clamp(2.1rem, 4.6vw, 3.3rem); line-height: 1.04; letter-spacing: -0.03em; font-weight: 620; max-width: 14ch; margin-bottom: 0.65rem; }
  .action { grid-area: action; display: grid; gap: 0.6rem; padding-bottom: 0.15rem; }
  .action .fine { margin: 0.1rem 0 0; text-align: center; max-width: none; }
  .plate { grid-area: plate; margin: clamp(2rem, 5vh, 3.2rem) 0 0; padding: clamp(1.2rem, 3vw, 2.2rem) 0 1rem;
    border-top: 1px solid var(--rule-strong); transition: background 0.2s; }
  .dragging .plate { background: var(--paper-2); }
  .plate :global(.key) { max-width: 780px; margin: 0 auto; }

  /* Buttons */
  .primary, .secondary { border-radius: 6px; padding: 0.7rem 1.15rem; font-weight: 600; min-height: 44px; }
  .primary { background: var(--ink); color: var(--paper); border: 0; }
  .primary:hover { background: #000; }
  .secondary { background: none; border: 1px solid var(--rule-strong); }
  .secondary:hover { border-color: var(--ink-2); }
  .primary:disabled, .secondary:disabled { opacity: 0.5; cursor: default; }
  .big { font-size: 1.02rem; padding: 0.85rem 1.2rem; min-height: 52px; }
  .link { background: none; border: 0; padding: 0; color: var(--ink-2); text-decoration: underline; text-underline-offset: 3px; font-size: inherit; }
  .link:hover { color: var(--ink); }

  /* Working: clean centered photo + single progress bar */
  .working { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 1.25rem; padding: 1.5rem 0 3rem; }
  .working-photo { max-width: min(480px, 100%); max-height: 48vh; object-fit: contain; border-radius: 4px; opacity: 0.88; }
  .working-status { width: 100%; max-width: 320px; text-align: center; }
  .working-label { margin: 0 0 0.6rem; font-size: 0.92rem; color: var(--ink-2); font-variant-numeric: tabular-nums; }
  .working-status .fine { text-wrap: balance; }
  .bar { height: 4px; background: var(--rule); border-radius: 99px; overflow: hidden; }
  .bar-fill { height: 100%; background: var(--ink); transition: width 0.25s ease; }

  /* Problem */
  .problem { display: grid; grid-template-columns: minmax(0, 5fr) minmax(0, 7fr); gap: 2rem 3.5rem; align-items: start; padding-top: clamp(1rem, 4vh, 2.5rem); }
  .problem h1 { max-width: 20ch; }
  .submitted { margin: 0; justify-self: end; }
  .thumb { display: block; max-width: 100%; max-height: 45vh; border-radius: 4px; }
  .actions { display: flex; gap: 0.7rem; flex-wrap: wrap; margin: 1.6rem 0 0; }
  .controls .actions { margin-top: 1.25rem; }
  details summary { cursor: pointer; }

  /* Result: open 2-column layout without boxes */
  .result { display: grid; grid-template-columns: minmax(300px, 24rem) minmax(0, 1fr); grid-template-areas: 'readout evidence' 'controls evidence';
    grid-template-rows: auto 1fr; gap: 0 3.5rem; align-items: start; padding-top: 0.5rem; }
  .readout { grid-area: readout; }
  .controls { grid-area: controls; }
  .evidence { grid-area: evidence; min-width: 0; position: sticky; top: 1.5rem; }

  .kind { margin-bottom: 0.85rem; }
  .kind select {
    width: 100%; font: inherit; font-weight: 500; padding: 0.5rem 2.2rem 0.5rem 0.7rem; min-height: 42px;
    border: 1px solid var(--rule-strong); border-radius: 6px; color: var(--ink);
    appearance: none;
    background: var(--paper) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='8'%3E%3Cpath d='M1 1l5 5 5-5' fill='none' stroke='%2345423b' stroke-width='1.5'/%3E%3C/svg%3E") no-repeat right 0.85rem center;
  }

  :is(.code, .alt-reading, .facts, .evidence) { transition: opacity 0.15s; }
  .result[aria-busy='true'] :is(.code, .alt-reading, .facts, .evidence) { opacity: 0.35; transition-delay: 0.25s; }
  .verdict { font-size: 0.95rem; letter-spacing: 0; margin: 0 0 0.75rem; display: flex; align-items: center; gap: 0.5rem; font-weight: 600; }
  .verdict::before { content: ''; width: 9px; height: 9px; border-radius: 50%; background: currentColor; flex: none; }
  .verdict.confirmed { color: var(--good); }
  .verdict.high { color: var(--ink); }
  .verdict.high::before { background: none; box-shadow: inset 0 0 0 2px var(--good); }
  .verdict.likely { color: var(--brass-text); }
  .verdict.low { color: var(--warn); }

  .code { display: flex; gap: 0.15rem; margin: 0 0 0.3rem -0.35rem; }
  .cut { display: grid; justify-items: center; background: none; border: 0; border-radius: 8px; padding: 0.15rem 0.35rem 0.35rem; min-width: 44px; }
  .cut:hover { background: var(--paper-2); }
  .cut.sel { background: var(--paper-2); outline: 2px solid var(--ink); outline-offset: -2px; }
  .pos { font-size: 0.72rem; color: var(--muted); font-weight: 600; }
  .digit { font-family: var(--mono); font-size: clamp(2.8rem, 6vw, 4rem); font-weight: 600; line-height: 1.05; font-variant-numeric: tabular-nums; color: var(--ink); }
  .code.low .digit { font-weight: 500; }
  .cut.weak .pos { color: var(--warn); }
  .cut.weak .digit { text-decoration: underline 3px var(--warn); text-underline-offset: 6px; }
  .cut.changed .digit { color: var(--brass-text); }

  .alt-reading { display: inline-flex; align-items: center; gap: 0.2rem; min-height: 44px; margin: 0.25rem 0 0 -0.35rem; padding: 0.2rem 0.4rem 0.2rem 0.5rem;
    background: none; border: 1px solid transparent; border-radius: 6px; font-family: var(--mono); font-size: 1.5rem; color: var(--ink-2); }
  .alt-reading:hover { border-color: var(--rule-strong); }
  .alt-reading .or { font-size: 0.85rem; color: var(--muted); margin-right: 0.3rem; font-family: var(--sans); }
  .alt-reading .d { min-width: 1.1ch; text-align: center; color: var(--ink); }
  .alt-reading .use { font-family: var(--sans); font-size: 0.82rem; font-weight: 600; color: var(--ink); border: 1px solid var(--rule-strong); border-radius: 6px; padding: 0.35rem 0.65rem; margin-left: 0.75rem; }
  .alt-reading:hover .use { border-color: var(--ink); }
  .alt-reading .d.differs, .cut.differs .digit { text-decoration: underline 2px var(--warn); text-underline-offset: 5px; }
  .cut.differs .pos { color: var(--warn); }

  .editrow { display: flex; align-items: center; margin-top: 0.25rem; }
  .editrow:empty { display: none; }
  .stepper { display: flex; align-items: center; gap: 0.45rem; flex-wrap: wrap; }
  .stepper-label { font-weight: 600; font-size: 0.9rem; min-width: 3.4rem; }
  .step { min-height: 40px; min-width: 88px; border: 1px solid var(--rule-strong); background: var(--paper); border-radius: 6px; font-weight: 600; font-size: 0.9rem; }
  .step:hover:not(:disabled) { border-color: var(--ink); }
  .step:disabled { opacity: 0.4; cursor: default; }
  .step.ghost { min-width: 0; border-color: transparent; background: none; text-decoration: underline; text-underline-offset: 3px; }

  .facts { margin-top: 0.65rem; display: grid; gap: 0.2rem; }
  .facts:empty { display: none; }
  .note { font-size: 0.85rem; color: var(--muted); margin: 0; }
  .note.lib { margin-top: 0.6rem; }
  .warn-text { color: var(--warn); }
  .action .note { margin-bottom: 0.5rem; }

  .sides { margin-top: 0.9rem; }
  .sides.first { margin: 1.25rem 0 0.85rem; }
  .wide { width: 100%; }

  /* Evidence tabs */
  .tabs { display: flex; align-items: center; justify-content: space-between; gap: 1rem; border-bottom: 1px solid var(--rule); margin-bottom: 0.9rem; }
  .switch { display: flex; gap: 1.5rem; }
  .switch button { border: 0; background: none; padding: 0; min-height: 42px; font-size: 0.92rem; font-weight: 600; color: var(--muted); border-bottom: 2px solid transparent; margin-bottom: -1px; border-radius: 0; }
  .switch button:hover { color: var(--ink); }
  .switch button.on { color: var(--ink); border-bottom-color: var(--ink); }
  .switch.shots img { width: 20px; height: 20px; object-fit: cover; border-radius: 3px; vertical-align: middle; margin-right: 0.3rem; }
  .below-gauge { margin-top: 0.6rem; }

  /* Footer */
  footer .inner { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem 1.5rem; padding-top: 1rem; padding-bottom: 1.1rem; position: relative; color: var(--muted); font-size: 0.82rem; }
  .footer-links { display: flex; gap: 1.1rem; align-items: center; margin-left: auto; }
  footer a { color: var(--ink-2); }
  footer a:hover { color: var(--ink); }

  /* Info dialog */
  .info-dialog {
    max-width: 540px; width: calc(100% - 2rem); border: 1px solid var(--rule-strong); border-radius: 10px;
    padding: 0; background: var(--paper); color: var(--ink); box-shadow: 0 12px 32px rgba(29, 28, 26, 0.16);
  }
  .info-dialog::backdrop { background: rgba(29, 28, 26, 0.35); }
  .dialog-head { display: flex; align-items: center; justify-content: space-between; padding: 0.95rem 1.25rem; border-bottom: 1px solid var(--rule); }
  .dialog-head h2 { margin: 0; font-size: 1rem; font-weight: 640; }
  .close { background: none; border: 0; padding: 0.25rem 0.45rem; color: var(--muted); font-size: 1rem; border-radius: 6px; }
  .close:hover { background: var(--paper-2); color: var(--ink); }
  .dialog-body { padding: 1rem 1.25rem 1.25rem; font-size: 0.88rem; line-height: 1.55; }
  .dialog-body p { margin: 0 0 0.7rem; }
  .dialog-body p:last-child { margin-bottom: 0; }
  .dialog-body .muted { color: var(--muted); }
  .dialog-body h3 { font-size: 0.86rem; font-weight: 640; margin: 1.1rem 0 0.45rem; }
  .rates { display: grid; grid-template-columns: 1fr auto; column-gap: 0; row-gap: 0.2rem; margin: 0 0 0.9rem; }
  .rates dt { color: var(--ink-2); }
  .rates dd { margin: 0; padding-left: 1.5rem; font-family: var(--mono); font-variant-numeric: tabular-nums; text-align: right; }
  .rates .current { color: var(--ink); font-weight: 600; }
  .rates span { font-weight: 400; color: var(--muted); }
  .rates .all { margin-top: 0.3rem; padding-top: 0.35rem; border-top: 1px solid var(--rule); }

  @media (max-width: 860px) {
    .intake { grid-template-columns: 1fr; grid-template-areas: 'intro' 'action' 'plate'; gap: 1.5rem; padding-top: 0.5rem; }
    .plate { margin-top: 0.5rem; }
    .result { grid-template-columns: 1fr; grid-template-areas: 'readout' 'controls' 'evidence'; gap: 1.5rem; }
    .sides.first { margin-top: 0; }
    .controls .actions { margin-top: 0; display: grid; grid-template-columns: 1fr 1fr; }
    .evidence { position: static; }
    .problem { grid-template-columns: 1fr; }
    .submitted { justify-self: stretch; }
    .thumb { width: 100%; max-height: 28vh; object-fit: cover; }
    .problem .actions { display: grid; }
    .footer-links { margin-left: 0; }
  }
</style>
