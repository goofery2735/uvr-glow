(() => {
  "use strict";

  const el = (id) => document.getElementById(id);

  const state = {
    models: [],
    model: null,
    stem: null,
    settings: {},
    track: null,
    running: false,
    blendMissing: [], // names of Blend's models that are not in the models folder
    delimitReady: false,
    status: { text: "", kind: "idle" },
  };

  // The three ways to make a result, in the order most people want them. Each
  // is a pair of settings underneath: blend wins, then deep_clean, then neither.
  const SOUNDS = [
    { key: "blend", label: "Blend", note: "Averages two of the best models. It scored highest in testing." },
    { key: "single", label: "One model", note: "Only the model you pick here." },
    { key: "deep", label: "Deep clean", note: "Mixes several models, then cleans up leftover vocals. The slowest." },
  ];

  // Blend writes its own two stems, whatever its models call theirs.
  const BLEND_STEMS = ["Instrumental", "Vocals"];
  const VOCAL_STEMS = ["vocals", "vocal", "voice"];
  const INSTRUMENTAL_STEMS = ["instrumental", "instrument", "other", "inst", "music", "no_vocals"];

  // Key and label mirror engine.CLEANUP_PRESETS; only the note is the UI's own.
  const PRESETS = [
    { key: "full", label: "Full", note: "Gentle, keeps the body" },
    { key: "balanced", label: "Balanced", note: "In the middle" },
    { key: "clean", label: "Clean", note: "Removes the most, can sound thinner" },
  ];

  // engine.COMBINE_MODES. "median" is deliberately absent: refine calls it flat
  // and no production path uses it.
  const COMBINE_MODES = [
    { key: "full", label: "Full", note: "Keeps the strongest of each model, most detail" },
    { key: "blend", label: "Average", note: "Smoother, a little less detail" },
  ];

  // engine.GLUE_MODES. The labels have to match engine's own word for word: the
  // log names the same fold the button picked.
  const GLUE_MODES = [
    { key: "gated", label: "Voice-safe", note: "Puts body back but leaves out the removed voices" },
    { key: "center", label: "Middle-safe", note: "Puts the sides and low body back, leaves the middle alone" },
    { key: "full", label: "Everything", note: "Puts everything back, voices included" },
  ];

  // engine.TTA_MODES. Each step up is another pass over the whole song, so the
  // note names the price.
  const TTA_MODES = [
    { key: "off", label: "Off", note: "Each model listens once. Blend always does this" },
    { key: "parity", label: "Parity", note: "Twice as long, evens out mistakes" },
    { key: "parity_swap", label: "Swap", note: "Three times as long, swaps left and right too" },
    { key: "offset", label: "Offset", note: "Twice as long, listens again slightly shifted and keeps the fullest" },
    { key: "pitch", label: "Pitch", note: "Three times as long, a semitone each way, keeps the fullest" },
  ];

  const FORMATS = [
    { key: "FLAC", label: "FLAC" },
    { key: "WAV", label: "WAV" },
    { key: "MP3", label: "MP3" },
  ];

  // The three stages one switch turns on together. None of them costs model time.
  const FULLNESS_CHAIN = ["hole_fill", "complement_member", "loudness_align"];

  // Each step of overlap multiplies the work across every model, so a typed 50
  // lands on 12 rather than quietly costing an hour.
  const OVERLAP_MIN = 2;
  const OVERLAP_MAX = 12;

  // Every on/off row and the engine setting it writes.
  const TOGGLES = [
    { id: "delimit", key: "delimit" },
    { id: "gpu", key: "gpu" },
    { id: "autocast", key: "autocast" },
    { id: "compile", key: "use_torch_compile" },
    { id: "gpu-first", key: "gpu_first" },
    { id: "vocal-sweep", key: "vocal_sweep" },
    { id: "repetition-fill", key: "repetition_fill" },
    { id: "stem-restore", key: "stem_restore" },
    { id: "glue", key: "glue" },
    { id: "override-seg", key: "override_segment" },
  ];

  // Log levels the bridge sends are info/warn/error; ok and muted are the UI's
  // own. Naming the whole set means a new level is a visible lookup miss rather
  // than an accidental fall into the grey.
  const LOG_CLASS = {
    error: "log-err",
    warn: "log-warn",
    ok: "log-ok",
    muted: "log-muted",
    info: "log-muted",
  };

  const STATUS_CLASS = { busy: "", error: "err", warn: "warn", idle: "" };

  const api = () => (window.pywebview && window.pywebview.api) || null;

  function stamp() {
    const d = new Date();
    return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  }

  function fmtDuration(seconds) {
    if (!seconds || seconds < 0) return "";
    const total = Math.round(seconds);
    const m = Math.floor(total / 60);
    const s = String(total % 60).padStart(2, "0");
    return `${m}:${s}`;
  }

  // ambient background: a 5-color blob field, cover-driven
  const BLOB_COUNT = 5;
  const FALLBACK_TRIPLET = [220, 0.7, 0.5];
  const DEFAULT_PALETTE = ["#0a6d68", "#08242c", "#17879c", "#051318", "#0e6459"];
  // The same five hexes are the initial-value of the --c0..--c4 @property
  // declarations in styles.css, which is what the page shows before boot().
  const DEFAULT_WEIGHTS = [0.42, 0.24, 0.15, 0.11, 0.08];

  // Colour maths lives in liquid.js (loaded first) so the two never drift apart.
  const { hexToHslTriplet, parseHslCss } = window.Liquid;

  function hslTripletCss(t) {
    return `hsl(${Math.round(((t[0] % 360) + 360) % 360)} ${Math.round(t[1] * 100)}% ${Math.round(t[2] * 100)}%)`;
  }

  function sampleCoverPixels(img, size) {
    const c = document.createElement("canvas");
    c.width = size; c.height = size;
    const ctx = c.getContext("2d", { willReadFrequently: true });
    ctx.drawImage(img, 0, 0, size, size);
    const d = ctx.getImageData(0, 0, size, size).data;
    const out = [];
    for (let i = 0; i < d.length; i += 4) {
      if (d[i + 3] < 128) continue;
      out.push([d[i], d[i + 1], d[i + 2]]);
    }
    return out;
  }

  function kmeansPalette(pixels, k) {
    if (!pixels.length) return null;
    k = Math.min(k, pixels.length);
    const centroids = [pixels[(Math.random() * pixels.length) | 0].slice()];
    while (centroids.length < k) {
      let sum = 0;
      const d2 = new Array(pixels.length);
      for (let i = 0; i < pixels.length; i++) {
        let best = Infinity;
        for (let j = 0; j < centroids.length; j++) {
          const dx = pixels[i][0] - centroids[j][0];
          const dy = pixels[i][1] - centroids[j][1];
          const dz = pixels[i][2] - centroids[j][2];
          const dd = dx * dx + dy * dy + dz * dz;
          if (dd < best) best = dd;
        }
        d2[i] = best;
        sum += best;
      }
      if (sum < 1e-6) {
        centroids.push(pixels[(Math.random() * pixels.length) | 0].slice());
        continue;
      }
      let pick = Math.random() * sum;
      let idx = 0;
      for (; idx < pixels.length - 1; idx++) {
        pick -= d2[idx];
        if (pick <= 0) break;
      }
      centroids.push(pixels[idx].slice());
    }
    const counts = new Array(k).fill(0);
    for (let iter = 0; iter < 12; iter++) {
      const sums = centroids.map(() => [0, 0, 0, 0]);
      for (let i = 0; i < pixels.length; i++) {
        let best = 0, bd = Infinity;
        for (let j = 0; j < k; j++) {
          const dx = pixels[i][0] - centroids[j][0];
          const dy = pixels[i][1] - centroids[j][1];
          const dz = pixels[i][2] - centroids[j][2];
          const dd = dx * dx + dy * dy + dz * dz;
          if (dd < bd) { bd = dd; best = j; }
        }
        sums[best][0] += pixels[i][0];
        sums[best][1] += pixels[i][1];
        sums[best][2] += pixels[i][2];
        sums[best][3]++;
      }
      for (let j = 0; j < k; j++) {
        if (sums[j][3] > 0) {
          centroids[j][0] = sums[j][0] / sums[j][3];
          centroids[j][1] = sums[j][1] / sums[j][3];
          centroids[j][2] = sums[j][2] / sums[j][3];
          counts[j] = sums[j][3];
        }
      }
    }
    const order = counts.map((n, i) => [n, i]).sort((a, b) => b[0] - a[0]);
    const total = order.reduce((s, [, i]) => s + counts[i], 0) || 1;
    return {
      colors: order.map(([, i]) => centroids[i]),
      weights: order.map(([n]) => n / total),
    };
  }

  const blobTint = { current: DEFAULT_PALETTE.map(hexToHslTriplet), curW: DEFAULT_WEIGHTS.slice() };

  function paintPalette(triplets) {
    const m0 = triplets[0];
    if (m0) {
      const tint = [m0[0], Math.min(0.3, m0[1]), 0.07];
      document.body.style.setProperty("--bg-tint", hslTripletCss(tint));
    }
    updateReadability(triplets);
  }

  function updateReadability(triplets) {
    let lum = 0;
    triplets.forEach((t, i) => {
      lum += t[2] * (DEFAULT_WEIGHTS[i] || 0.1);
    });
    document.body.classList.toggle("bright", lum > 0.52);
  }

  function padWeights(weights, filler) {
    const out = weights.slice(0, BLOB_COUNT);
    while (out.length < BLOB_COUNT) out.push(filler);
    return out;
  }

  function setBlobPalette(colors, weights) {
    const target = colors.map((c) => parseHslCss(c) || hexToHslTriplet(c));
    // a low-colour cover yields fewer than five centroids, so repeat what there is
    while (target.length < BLOB_COUNT) target.push(target[target.length % target.length] || FALLBACK_TRIPLET);
    const targetW = padWeights(weights.length ? weights : DEFAULT_WEIGHTS, 0.05);
    blobTint.current = target.slice(0, BLOB_COUNT);
    blobTint.curW = targetW.slice(0, BLOB_COUNT);
    paintPalette(blobTint.current);
    window.Liquid.setPalette({ colors: colors.slice(0, BLOB_COUNT), weights: blobTint.curW });
  }

  function paletteFromArt(url) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        // No try/catch here on purpose: the art is a data: URL built by
        // engine.probe_audio, so the canvas is never tainted and getImageData
        // cannot raise a SecurityError. img.onerror below is the real failure
        // path, and a fully transparent cover is handled by the null palette.
        const pixels = sampleCoverPixels(img, 48);
        const pal = kmeansPalette(pixels, 5);
        resolve(pal ? { colors: pal.colors.map(([r, g, b]) => window.Liquid.fieldCss(r, g, b)), weights: pal.weights } : null);
      };
      img.onerror = () => resolve(null);
      img.src = url;
    });
  }

  // log and status
  function errText(e) {
    return String(e && e.message ? e.message : e);
  }

  function logLine(text, level) {
    const log = el("log");
    const line = document.createElement("div");
    line.className = "log-line";
    const t = document.createElement("span");
    t.className = "log-t";
    t.textContent = stamp();
    const msg = document.createElement("span");
    msg.className = LOG_CLASS[level] || "log-muted";
    msg.textContent = text;
    line.append(t, msg);
    log.appendChild(line);
    while (log.children.length > 400) log.removeChild(log.firstChild);
    log.scrollTop = log.scrollHeight;
  }

  // Opens or closes a section by growing its height, so what is below it slides
  // instead of jumping. The section is `hidden` while it is shut.
  const folds = new WeakMap();
  function fold(node, open, instant) {
    const known = folds.get(node);
    const isOpen = known ? known.open : !node.hidden;
    if (isOpen === open) return;
    const from = node.hidden ? 0 : node.offsetHeight;
    if (known && known.motion) known.motion.cancel();
    const entry = { open, motion: null };
    folds.set(node, entry);
    node.hidden = false;
    const to = open ? node.scrollHeight : 0;
    if (instant || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      node.hidden = !open;
      return;
    }
    const spring = getComputedStyle(document.documentElement).getPropertyValue("--ease-pop").trim();
    node.style.overflow = "hidden";
    entry.motion = node.animate(
      [{ height: `${from}px`, opacity: open ? 0 : 1 }, { height: `${to}px`, opacity: open ? 1 : 0 }],
      open ? { duration: 460, easing: spring || "ease-out" } : { duration: 220, easing: "ease-out" }
    );
    entry.motion.onfinish = () => {
      entry.motion = null;
      node.style.overflow = "";
      node.hidden = !open;
    };
  }

  // A row of choices with one pill behind the picked one. The pill's two ends are
  // on their own springs: the end it is heading for goes first and the other
  // catches up, so it stretches across and settles like a drop of liquid.
  const LEAD = { response: 0.3, ratio: 0.82 };
  const TRAIL = { response: 0.44, ratio: 0.78 };
  const segs = new Map();
  function renderSeg(rowId, options, value, onPick) {
    const row = el(rowId);
    const signature = options.map((o) => `${o.key}:${o.label}`).join("|");
    let seg = segs.get(rowId);
    const fresh = !seg || seg.signature !== signature;
    if (!seg) {
      const pill = document.createElement("span");
      pill.className = "seg-pill";
      seg = {
        pill,
        left: new window.Liquid.Spring(0, LEAD, (v) => pill.style.setProperty("--l", v.toFixed(4))),
        right: new window.Liquid.Spring(1, LEAD, (v) => pill.style.setProperty("--r", v.toFixed(4))),
      };
      segs.set(rowId, seg);
    }
    seg.onPick = onPick;
    if (fresh) {
      seg.signature = signature;
      row.replaceChildren(
        seg.pill,
        ...options.map((o) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.textContent = o.label;
          btn.addEventListener("click", () => seg.onPick(o.key));
          return btn;
        })
      );
    }
    const index = options.findIndex((o) => o.key === value);
    [...row.querySelectorAll("button")].forEach((btn, i) => btn.setAttribute("aria-pressed", String(i === index)));
    seg.pill.hidden = index < 0;
    if (index < 0) return;
    const l = index / options.length;
    const r = (index + 1) / options.length;
    if (fresh || row.offsetWidth === 0) {
      seg.left.jump(l);
      seg.right.jump(r);
    } else if (l !== seg.left.target || r !== seg.right.target) {
      const rightward = l > seg.left.target;
      seg.left.to(l, undefined, rightward ? TRAIL : LEAD);
      seg.right.to(r, undefined, rightward ? LEAD : TRAIL);
    }
  }

  // One settings row of choices with its explanation. The engine trims and
  // lowercases a stored value before looking it up, so do the same here or a
  // hand-edited file runs one mode and shows another.
  function renderChoice(rowId, noteId, modes, settingKey, fallback) {
    const key = String(state.settings[settingKey] || fallback).trim().toLowerCase();
    const active = modes.find((m) => m.key === key);
    renderSeg(rowId, modes, key, (picked) => changeSetting(settingKey, picked));
    el(noteId).textContent = active ? active.note : key;
  }

  function changeSetting(key, value) {
    state.settings[key] = value;
    touchSettings();
    renderSettings();
    flushPersist();
  }

  // The line under the button: hidden while there is nothing to say.
  function renderRun() {
    const { text, kind } = state.status;
    const busy = state.running;
    if (text) {
      el("status-text").textContent = text;
      el("status-text").className = STATUS_CLASS[kind] || "";
    }
    if (busy || !text) el("progress-pct").hidden = false;
    // the bar and its number leave with the run, the words may stay
    el("progress-track").hidden = !busy;
    if (!busy) el("progress-pct").hidden = true;
    fold(el("run"), busy || !!text);
  }

  // "Separating - pass 1/2 - run 2/2 (shifted) - 40%" is the engine's wording.
  // The number is already on the bar, so say the rest like a person would.
  function plainActivity(text) {
    const parts = String(text).split(" - ").filter((p) => !/^\d+%$/.test(p));
    return parts
      .map((p) =>
        p
          .replace(/^pass (\d+)\/(\d+)$/, "model $1 of $2")
          .replace(/^run (\d+)\/(\d+).*$/, "round $1 of $2")
      )
      .join(", ");
  }

  function setActivity(text) {
    if (state.running && state.status.kind === "busy") setStatus(plainActivity(text), "busy");
  }

  function setStatus(text, kind) {
    state.status = { text, kind };
    renderRun();
  }

  function toast(text) {
    let node = document.querySelector(".toast");
    if (!node) {
      node = document.createElement("div");
      node.className = "toast";
      document.body.appendChild(node);
      void node.offsetWidth;
    }
    node.textContent = text;
    node.classList.add("show");
    clearTimeout(node._t);
    node._t = setTimeout(() => node.classList.remove("show"), 2600);
  }

  function setProgress(done, total) {
    const pct = pctOf(done, total);
    el("progress-track").classList.toggle("indeterminate", pct === 0);
    el("progress-fill").style.width = `${pct}%`;
    el("progress-pct").textContent = pct ? `${pct}%` : "";
  }

  function pctOf(done, total) {
    return total > 0 ? Math.min(100, Math.round((Number(done) / Number(total)) * 100)) : 0;
  }

  // what the main screen is set to
  function currentSound() {
    return state.settings.blend ? "blend" : state.settings.deep_clean ? "deep" : "single";
  }

  function stemRole(raw) {
    const key = String(raw || "").trim().toLowerCase();
    if (VOCAL_STEMS.includes(key)) return "vocals";
    if (INSTRUMENTAL_STEMS.includes(key)) return "instrumental";
    return key;
  }

  function stemOptions() {
    const raws = currentSound() === "blend" ? BLEND_STEMS : (state.model && state.model.stems) || [];
    const pretty = { vocals: "Vocals", instrumental: "Instrumental" };
    const order = { instrumental: 0, vocals: 1 };
    return raws
      .map((raw) => ({ raw, role: stemRole(raw) }))
      .map((o) => ({ ...o, label: pretty[o.role] || o.raw }))
      .sort((a, b) => (order[a.role] ?? 2) - (order[b.role] ?? 2));
  }

  // Every model names its stems its own way, so a change of model or sound keeps
  // what the user asked for by meaning, not by spelling. null means both.
  function alignStem() {
    const options = stemOptions();
    if (!options.length) return;
    if (currentSound() === "deep") {
      // deep clean only makes the instrumental
      state.stem = (options.find((o) => o.role === "instrumental") || options[0]).raw;
    } else if (state.stem !== null) {
      const match = options.find((o) => o.raw === state.stem) || options.find((o) => o.role === stemRole(state.stem));
      state.stem = (match || options[0]).raw;
    }
    state.settings.stem = state.stem;
  }

  function pickSound(key) {
    state.settings.blend = key === "blend";
    state.settings.deep_clean = key === "deep";
    alignStem();
    touchSettings();
    renderMain();
    flushPersist();
  }

  // Why the button cannot be pressed, in words, or "" when it can.
  function blockedReason() {
    if (currentSound() === "blend") {
      return state.blendMissing.length
        ? `Blend needs ${state.blendMissing.map(shortName).join(" and ")} in the models folder.`
        : "";
    }
    if (!state.model) return "No models found. Put a model's .ckpt and .yaml in the models folder.";
    if (state.model.loadable === false) {
      return `${state.model.unsupported_reason}. The file is fine, so downloading it again won't help.`;
    }
    return "";
  }

  // rendering
  function renderMain(instant) {
    const sound = currentSound();
    renderSeg("sound-row", SOUNDS, sound, pickSound);
    el("sound-note").textContent =
      sound === "blend" && state.blendMissing.length ? blockedReason() : SOUNDS.find((s) => s.key === sound).note;
    fold(el("model-fold"), sound !== "blend", instant);
    const delimit = el("delimit");
    delimit.disabled = !state.delimitReady;
    delimit.setAttribute("aria-pressed", String(state.delimitReady && !!state.settings.delimit));
    el("delimit-note").textContent = state.delimitReady
      ? "Brings back the punch that loud mastering squashed out"
      : "Needs becruily_delimit.ckpt in the models folder";
    fold(el("stem-fold"), sound !== "deep", instant);
    renderStems();
    renderModels();
    renderModelField();
    renderGo();
  }

  function renderModels() {
    const list = el("model-list");
    list.innerHTML = "";
    state.models.forEach((m) => {
      const blocked = m.loadable === false;
      const li = document.createElement("li");
      li.className =
        "dd-item" +
        (state.model && m.file === state.model.file ? " selected" : "") +
        (blocked ? " unsupported" : "");
      li.setAttribute("role", "option");
      li.setAttribute("aria-selected", String(!!state.model && m.file === state.model.file));
      if (blocked && m.unsupported_reason) li.title = m.unsupported_reason;
      li.textContent = blocked ? `${shortName(m.friendly)} (unsupported)` : shortName(m.friendly);
      li.addEventListener("click", () => {
        selectModel(m.file);
        closeDropdown();
      });
      list.appendChild(li);
    });
  }

  function renderModelField() {
    el("model-value").textContent = state.model ? shortName(state.model.friendly) : "No models found";
    el("model-hint").textContent =
      currentSound() === "blend" ? "" : blockedReason() || (currentSound() === "deep" ? "This model leads the mix." : "");
  }

  // Models to mix: the deep-clean members picked by hand, lead first. Tapping a
  // model gives it the next free seat, tapping it again frees its seat and the
  // ones behind it move up. No picks means the engine's automatic choice.
  function blendCap() {
    const n = Number(state.settings.ensemble_members);
    return Number.isFinite(n) ? Math.max(2, Math.min(5, Math.round(n))) : 3;
  }

  function blendOrder() {
    const order = Array.isArray(state.settings.ensemble_order) ? state.settings.ensemble_order : [];
    const known = new Set(state.models.filter((m) => m.blendable).map((m) => m.file));
    return order.filter((f, i) => known.has(f) && order.indexOf(f) === i).slice(0, blendCap());
  }

  function setBlendOrder(order) {
    state.settings.ensemble_order = order;
    touchSettings();
    renderBlend();
    flushPersist();
  }

  function shortName(friendly) {
    const parts = String(friendly || "").split("|");
    return parts[parts.length - 1].trim();
  }

  function renderBlend() {
    const list = el("blend-list");
    const order = blendOrder();
    const cap = blendCap();
    list.innerHTML = "";
    state.models
      .filter((m) => m.blendable)
      .forEach((m) => {
        const seat = order.indexOf(m.file);
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "blend-item";
        btn.title = m.friendly;
        btn.setAttribute("aria-pressed", String(seat >= 0));
        const badge = document.createElement("span");
        badge.className = "blend-seat";
        badge.textContent = seat >= 0 ? String(seat + 1) : "";
        const name = document.createElement("span");
        name.textContent = shortName(m.friendly);
        btn.append(badge, name);
        btn.addEventListener("click", () => {
          const now = blendOrder();
          if (seat >= 0) setBlendOrder(now.filter((f) => f !== m.file));
          else if (now.length < cap) setBlendOrder([...now, m.file]);
        });
        list.appendChild(btn);
      });
    el("blend-note").textContent = !order.length
      ? "Picked for you. Tap models to choose your own, in order."
      : order.length < cap
        ? `Room for ${cap - order.length} more, or the rest fill in by themselves. Tap one again to drop it.`
        : "Your order, number 1 leads. Tap one again to drop it.";
  }

  function renderStems() {
    const options = stemOptions();
    if (!options.length) return;
    renderSeg(
      "stem-row",
      [...options.map((o) => ({ key: o.raw, label: o.label })), { key: "", label: "Both" }],
      state.stem === null ? "" : state.stem,
      (key) => {
        state.stem = key || null;
        state.settings.stem = state.stem;
        touchSettings();
        renderStems();
        flushPersist();
      }
    );
  }

  function renderTrack() {
    const t = state.track;
    if (!t) return;
    const img = el("art-img");
    el("title").textContent = t.title || t.name;
    el("artist").textContent = [t.artist, t.album].filter(Boolean).join(" - ") || t.name;
    el("track-info").textContent = [fmtDuration(t.duration), (t.name.split(".").pop() || "").toUpperCase()]
      .filter(Boolean)
      .join("  ·  ");
    img.hidden = !t.art;
    el("art-empty").hidden = !!t.art;
    if (t.art) img.src = t.art;
    else img.removeAttribute("src");
  }

  function renderSettings() {
    const s = state.settings;
    el("out-dir").textContent = s.output_dir || "not set";
    // A file written before the cap can still carry a bigger overlap. Clamp the
    // stored value too, so the run and the display agree.
    s.overlap = Math.min(OVERLAP_MAX, Math.max(OVERLAP_MIN, s.overlap));
    el("overlap").value = s.overlap;
    el("segment").value = s.segment_size;
    el("pitch").value = s.pitch_shift;
    el("norm").value = s.normalization;
    el("amp").value = s.amplification;
    TOGGLES.forEach(({ id, key }) => {
      if (id !== "delimit") el(id).setAttribute("aria-pressed", String(!!s[key]));
    });
    // all three or none, so a file with one of the three on reads as off until a
    // click settles it
    el("fullness").setAttribute("aria-pressed", String(FULLNESS_CHAIN.every((key) => !!s[key])));
    // the engine uppercases this before handing it to the writer
    renderSeg("format-row", FORMATS, String(s.output_format || "FLAC").toUpperCase(), (key) =>
      changeSetting("output_format", key)
    );
    renderBlend();
    renderChoice("preset-row", "preset-note", PRESETS, "cleanup_preset", "full");
    renderChoice("combine-row", "combine-note", COMBINE_MODES, "combine_mode", "full");
    renderChoice("tta-row", "tta-note", TTA_MODES, "member_tta", "off");
    renderChoice("fold-row", "fold-note", GLUE_MODES, "glue_mode", "center");
    const shut = el("sheet").hidden;
    fold(el("glue-fold"), !!s.glue, shut);
    fold(el("segment-fold"), !!s.override_segment, shut);
  }

  function renderGo() {
    const btn = el("go");
    btn.classList.toggle("running", state.running);
    el("go-label").textContent = state.running ? "Stop" : "Separate";
    btn.disabled = state.running ? false : !state.track || !!blockedReason();
  }

  // dropdowns
  function closeDropdown() {
    el("model-dd").classList.remove("open");
  }

  function wireDropdown(fieldId, ddId) {
    el(fieldId).addEventListener("click", (ev) => {
      ev.stopPropagation();
      const dd = el(ddId);
      const open = dd.classList.contains("open");
      closeDropdown();
      if (!open) {
        dd.classList.add("open");
        fitDropdownList(dd);
      }
    });
  }

  function fitDropdownList(dd) {
    const field = dd.querySelector(".dd-field");
    const list = dd.querySelector(".dd-list");
    if (!field || !list) return;
    const rect = field.getBoundingClientRect();
    const below = window.innerHeight - rect.bottom - 18;
    const above = rect.top - 18;
    const needed = list.scrollHeight + 10;
    const flip = needed > below && above > below;
    dd.classList.toggle("dd-up", flip);
    const room = flip ? above : below;
    list.style.maxHeight = `${Math.max(132, Math.min(300, room))}px`;
    list.scrollTop = 0;
    const selected = list.querySelector(".dd-item.selected");
    if (selected) list.scrollTop = Math.max(0, selected.offsetTop - list.clientHeight + selected.offsetHeight + 4);
  }

  function selectModel(file) {
    const model = state.models.find((m) => m.file === file) || state.models[0] || null;
    state.model = model;
    state.settings.model = model ? model.file : null;
    alignStem();
    touchSettings();
    renderMain();
    flushPersist();
  }

  // backend
  let saveTimer = null;
  let saving = false;
  let saveAgain = false;
  let revision = 0;
  let saveFailed = false;

  async function persistSettings() {
    if (saveTimer) {
      clearTimeout(saveTimer);
      saveTimer = null;
    }
    if (saving) {
      saveAgain = true;
      return;
    }
    const bridge = api();
    if (!bridge || !bridge.save_settings) return;
    const snapshot = revision;
    saving = true;
    try {
      const payload = {
        ...state.settings,
        model: state.model ? state.model.file : null,
        stem: state.stem,
      };
      const saved = await bridge.save_settings(payload);
      if (saved && saved.settings && revision === snapshot) {
        state.settings = saved.settings;
        saveFailed = false;
      }
    } catch (e) {
      // The bridge raises when settings.json cannot be written, and the local
      // copy is still holding the optimistic value. Say so, or the sheet claims
      // a setting that reverts at next launch.
      if (!saveFailed) {
        saveFailed = true;
        logLine(`Settings not saved: ${errText(e)}`, "error");
        setStatus("Your settings couldn't be saved", "warn");
      }
    }
    saving = false;
    if (saveAgain) {
      saveAgain = false;
      void persistSettings();
    }
  }

  function schedulePersist(delay) {
    if (saveTimer) clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      saveTimer = null;
      void persistSettings();
    }, delay || 300);
  }

  function flushPersist() {
    if (saveTimer) {
      clearTimeout(saveTimer);
      saveTimer = null;
    }
    void persistSettings();
  }

  function touchSettings() {
    revision++;
  }

  async function bootstrap() {
    const bridge = api();
    if (!bridge) {
      setStatus("The app's engine isn't answering. Close it and open it again.", "error");
      logLine("Backend unavailable", "error");
      return;
    }
    let payload;
    try {
      payload = await bridge.get_state();
    } catch (e) {
      // A real fault in the backend is not a missing backend. Saying "no
      // backend" here sends the reader after the wrong problem.
      setStatus("Something went wrong while starting. Details has the reason.", "error");
      logLine(`Could not read the app state: ${errText(e)}`, "error");
      return;
    }
    if (!payload) {
      setStatus("The app's engine isn't answering. Close it and open it again.", "error");
      logLine("Backend unavailable", "error");
      return;
    }
    state.models = payload.models || [];
    state.settings = payload.settings || {};
    state.track = payload.track || null;
    state.model = state.models.find((m) => m.file === state.settings.model) || state.models[0] || null;
    state.stem = state.settings.stem ?? null;
    state.blendMissing = payload.blend_missing || [];
    state.delimitReady = !!payload.delimit_ready;
    alignStem();
    renderTrack();
    renderSettings();
    renderMain(true);
    setStatus("", "idle");
    logLine(`${state.models.length} models found`, "ok");
  }

  async function applyTrackPalette(track) {
    if (!track || !track.art) {
      setBlobPalette(DEFAULT_PALETTE, DEFAULT_WEIGHTS);
      return;
    }
    const pal = await paletteFromArt(track.art);
    if (pal) setBlobPalette(pal.colors, pal.weights);
    else setBlobPalette(DEFAULT_PALETTE, DEFAULT_WEIGHTS);
  }

  async function loadTrack(track) {
    if (!track) {
      logLine("A track came back with no details, so nothing was loaded", "warn");
      return;
    }
    state.track = track;
    renderTrack();
    renderGo();
    setStatus("", "idle");
    await applyTrackPalette(track);
    logLine(`Loaded ${track.name}`, "ok");
  }

  async function pickFile() {
    const bridge = api();
    if (!bridge || state.running) return;
    try {
      const res = await bridge.pick_file();
      if (!res || res.cancelled) return;
      if (res.error) {
        logLine(res.error, "error");
        setStatus(res.error, "error");
        return;
      }
      await loadTrack(res.track);
    } catch (e) {
      logLine(errText(e), "error");
    }
  }

  async function startRun() {
    const bridge = api();
    if (!bridge || state.running || !state.track) return;
    state.running = true;
    renderGo();
    setProgress(0, 1);
    setStatus("Getting ready", "busy");
    logLine(state.stem ? `Keeping: ${state.stem}` : "Keeping both", "muted");
    try {
      const res = await bridge.start({
        model: state.model ? state.model.file : null,
        stem: state.stem,
        input: state.track.path,
      });
      if (!res || res.error) {
        failRun((res && res.error) || "The engine took the job and reported nothing back");
      }
    } catch (e) {
      failRun(errText(e));
    }
  }

  async function stopRun() {
    const bridge = api();
    if (!bridge || !state.running) return;
    setStatus("Stopping", "warn");
    try {
      const res = await bridge.stop();
      if (res && res.error) {
        // The engine is still running. Do not call finishRun: that would claim
        // the opposite, and the truth is the stop was never delivered.
        logLine(res.error, "error");
        setStatus("Still running", "warn");
      }
    } catch (e) {
      logLine(`Stop request failed: ${errText(e)}`, "error");
      setStatus("Still running", "warn");
    }
  }

  function failRun(message) {
    logLine(message, "error");
    state.running = false;
    renderGo();
    // the first sentence is the reason, the rest is in Details
    setStatus(message.length > 220 ? `${message.slice(0, 217)}...` : message, "error");
  }

  function finishRun(kind, payload) {
    if (kind === "stopped") {
      state.running = false;
      renderGo();
      setStatus("Stopped", "warn");
      logLine("Run stopped", "warn");
      return;
    }
    const files = (payload && payload.files) || [];
    if (!files.length) {
      // The engine reports a run that wrote nothing as finished, and a green
      // Done over an empty folder is worse than a visible failure.
      failRun("The run finished but wrote no files");
      return;
    }
    state.running = false;
    renderGo();
    const folder = String((payload && payload.output_dir) || state.settings.output_dir || "").split(/[\\/]/).filter(Boolean).pop();
    setStatus(`Done, saved in ${folder || "your folder"}`, "idle");
    files.forEach((f) => logLine(`Wrote ${f.split(/[\\/]/).pop()}`, "ok"));
    void Player.load(files);
  }

  // The messages engine.BridgeEvent puts on the bridge. The field names are the
  // Python ones verbatim (output_dir, not outputDir), because these are the keys
  // the JSON already carries and the handler below reads.
  /**
   * @typedef {Object} LogBridgeEvent
   * @property {"log"} type
   * @property {string} text
   * @property {string} level
   */

  /**
   * @typedef {Object} ActivityBridgeEvent
   * @property {"activity"} type
   * @property {string} text
   */

  /**
   * @typedef {Object} ProgressBridgeEvent
   * @property {"progress"} type
   * @property {number} done
   * @property {number} total
   */

  /**
   * engine.TrackInfo, the payload inside a track event.
   * @typedef {Object} TrackInfo
   * @property {string} path
   * @property {string} name
   * @property {string} title
   * @property {string} artist
   * @property {string} album
   * @property {number} duration
   * @property {string | null} art
   */

  /**
   * @typedef {Object} TrackBridgeEvent
   * @property {"track"} type
   * @property {TrackInfo} track
   */

  /**
   * engine.SeparationResult plus the type tag, so done carries what was written.
   * @typedef {Object} DoneBridgeEvent
   * @property {"done"} type
   * @property {string[]} files
   * @property {string} output_dir
   * @property {number} elapsed
   * @property {string} device
   */

  /**
   * @typedef {Object} StoppedBridgeEvent
   * @property {"stopped"} type
   */

  /**
   * @typedef {Object} ErrorBridgeEvent
   * @property {"error"} type
   * @property {string} message
   */

  /**
   * @typedef {LogBridgeEvent | ActivityBridgeEvent | ProgressBridgeEvent
   *   | TrackBridgeEvent | DoneBridgeEvent | StoppedBridgeEvent
   *   | ErrorBridgeEvent} BridgeEvent
   */

  /**
   * @param {BridgeEvent} payload
   */
  window.uvrGlowEvent = (payload) => {
    if (!payload || !payload.type) return;
    // The one entry point for messages from another process, so every field is
    // normalised once here rather than trusted to be the right type at each use.
    const text = payload.text == null ? "" : String(payload.text);
    if (payload.type === "log") {
      logLine(text, payload.level || "muted");
    } else if (payload.type === "activity") {
      // names the pass a run of several models is on
      setActivity(text);
    } else if (payload.type === "progress") {
      setProgress(payload.done, payload.total);
    } else if (payload.type === "track") {
      void loadTrack(payload.track);
    } else if (payload.type === "done") {
      finishRun("done", payload);
    } else if (payload.type === "stopped") {
      finishRun("stopped");
    } else if (payload.type === "error") {
      failRun(payload.message ? String(payload.message) : "Unknown error");
    }
  };

  // player: a now-playing card. Each result is decoded into memory and only
  // one is heard at a time; back and forward swap results at the same moment
  // in the song, so two separations can be compared without losing the spot.
  const Player = (() => {
    let ctx = null;
    let tracks = []; // { name, path, buffer }
    let index = 0;
    let source = null;
    let playing = false;
    let offset = 0; // seconds into the song while paused
    let startedAt = 0; // ctx time that maps to offset 0 while playing
    let raf = 0;
    let dragging = false;
    let loadId = 0;
    let base = ""; // the source song's name, stripped from result names

    const PLAY_ICON = '<path d="M7 4.5v15l12.5-7.5z"/>';
    const PAUSE_ICON = '<path d="M6.5 4.5h4v15h-4zM13.5 4.5h4v15h-4z"/>';

    function fmt(sec) {
      const s = Math.max(0, Math.floor(sec));
      return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    }

    // "Vocals_Song name" -> "Vocals", "instrument_clip" -> "Instrument": the card names the result, not the file.
    function resultLabel(name) {
      let label = name;
      if (base) label = label.split(base).join(" ");
      label = label.replace(/[_()[\]]+/g, " ").replace(/\s*-\s*$/, "").replace(/\s+/g, " ").trim();
      if (!label) label = name;
      return label.charAt(0).toUpperCase() + label.slice(1);
    }

    function current() {
      return tracks[index] || null;
    }

    function duration() {
      const t = current();
      return t && t.buffer ? t.buffer.duration : 0;
    }

    function position() {
      if (!playing) return offset;
      return Math.min(duration(), ctx.currentTime - startedAt);
    }

    function stopSource() {
      if (!source) return;
      source.onended = null;
      try { source.stop(); } catch (_) { /* never started */ }
      source.disconnect();
      source = null;
    }

    function startSource(at) {
      const t = current();
      if (!t || !t.buffer) return;
      const when = ctx.currentTime + 0.03;
      startedAt = when - at;
      source = ctx.createBufferSource();
      source.buffer = t.buffer;
      source.connect(ctx.destination);
      source.start(when, Math.min(at, t.buffer.duration));
    }

    function renderTime() {
      const pos = position();
      const dur = duration();
      if (!dragging) {
        const frac = dur > 0 ? pos / dur : 0;
        el("seek").value = String(Math.round(frac * 1000));
        el("seek").style.setProperty("--pos", `${(frac * 100).toFixed(2)}%`);
        el("time-now").textContent = fmt(pos);
      }
      el("time-total").textContent = fmt(dur);
      if (playing && pos >= dur - 0.01) {
        pause();
        offset = 0;
        renderTime();
        return;
      }
      if (playing) raf = requestAnimationFrame(renderTime);
    }

    function renderCard() {
      const t = current();
      const song = state.track;
      el("np-title").textContent = t
        ? `${resultLabel(t.name)}${tracks.length > 1 ? `  ·  ${index + 1}/${tracks.length}` : ""}`
        : "Nothing playing";
      el("np-artist").textContent = song ? song.artist || song.title || song.name : "";
      el("np-album").textContent = song ? song.album || (song.artist ? song.title : "") || "" : "";
      const art = song && song.art;
      el("np-art").hidden = !art;
      el("np-art-empty").style.display = art ? "none" : "";
      if (art) el("np-art").src = art;
      el("play-icon").innerHTML = playing ? PAUSE_ICON : PLAY_ICON;
      el("play").setAttribute("aria-label", playing ? "Pause" : "Play");
      el("play").disabled = !(t && t.buffer);
      el("np-prev").disabled = tracks.length < 2;
      el("np-next").disabled = tracks.length < 2;
    }

    async function play() {
      const t = current();
      if (playing || !t || !t.buffer) return;
      if (ctx.state === "suspended") await ctx.resume();
      if (offset >= duration()) offset = 0;
      startSource(offset);
      playing = true;
      renderCard();
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(renderTime);
    }

    function pause() {
      if (!playing) return;
      offset = position();
      stopSource();
      playing = false;
      cancelAnimationFrame(raf);
      renderCard();
    }

    function seekTo(sec) {
      const target = Math.max(0, Math.min(duration(), sec));
      if (playing) {
        stopSource();
        startSource(target);
      } else {
        offset = target;
      }
      renderTime();
    }

    function step(dir) {
      if (tracks.length < 2) return;
      const pos = position();
      const wasPlaying = playing;
      stopSource();
      playing = false;
      index = (index + dir + tracks.length) % tracks.length;
      offset = Math.min(pos, duration());
      renderCard();
      renderTime();
      if (wasPlaying) void play();
    }

    async function decode(t, url, id) {
      try {
        const res = await fetch(url);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const buffer = await ctx.decodeAudioData(await res.arrayBuffer());
        if (id === loadId) t.buffer = buffer;
      } catch (e) {
        if (id === loadId) logLine(`Player could not load ${t.name}: ${errText(e)}`, "error");
      }
    }

    async function load(paths) {
      const bridge = api();
      if (!bridge || !bridge.player_tracks || !paths.length) return;
      let res;
      try {
        res = await bridge.player_tracks(paths);
      } catch (e) {
        logLine(`Player: ${errText(e)}`, "error");
        return;
      }
      if (!res || res.error) {
        logLine(`Player: ${(res && res.error) || "no tracks"}`, "warn");
        return;
      }
      const id = ++loadId;
      pause();
      offset = 0;
      index = 0;
      if (!ctx) ctx = new AudioContext({ latencyHint: "playback" });
      base = state.track ? state.track.name.replace(/\.\w+$/, "") : "";
      tracks = res.tracks.map((info) => ({ name: info.name, path: info.path, buffer: null }));
      renderCard();
      fold(el("player"), true);
      await Promise.all(tracks.map((t, i) => decode(t, res.tracks[i].url, id)));
      if (id !== loadId) return;
      tracks = tracks.filter((t) => t.buffer);
      renderCard();
      renderTime();
    }

    function wire() {
      el("play").addEventListener("click", () => (playing ? pause() : play()));
      el("np-prev").addEventListener("click", () => step(-1));
      el("np-next").addEventListener("click", () => step(1));
      const seek = el("seek");
      seek.addEventListener("input", () => {
        dragging = true;
        const frac = Number(seek.value) / 1000;
        seek.style.setProperty("--pos", `${(frac * 100).toFixed(2)}%`);
        el("time-now").textContent = fmt(frac * duration());
      });
      seek.addEventListener("change", () => {
        dragging = false;
        seekTo((Number(seek.value) / 1000) * duration());
      });
      document.addEventListener("keydown", (ev) => {
        // Space toggles playback unless the user is typing in a field.
        if (ev.code !== "Space" || el("player").hidden) return;
        const tag = (ev.target && ev.target.tagName) || "";
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "BUTTON") return;
        ev.preventDefault();
        if (playing) pause(); else void play();
      });
    }

    return { load, wire };
  })();

  // wiring
  function wireSettingsSheet() {
    const sheet = el("sheet");
    const panel = sheet.querySelector(".sheet-panel");
    let closeTimer = null;

    // The panel hangs right below the gear, so it starts as a drop there.
    const underGear = (home) => {
      const gear = el("win-settings").getBoundingClientRect();
      return { left: gear.left, right: gear.right, top: home.top, bottom: home.top + 10 };
    };

    const open = () => {
      if (closeTimer) {
        clearTimeout(closeTimer);
        closeTimer = null;
      }
      if (!sheet.hidden && sheet.classList.contains("open")) return;
      sheet.hidden = false;
      void sheet.offsetWidth;
      sheet.classList.add("open");
      window.Liquid.morph(panel, underGear, true);
    };

    const close = () => {
      flushPersist();
      if (sheet.hidden || !sheet.classList.contains("open")) return;
      sheet.classList.remove("open");
      window.Liquid.morph(panel, underGear, false);
      closeTimer = setTimeout(() => {
        closeTimer = null;
        sheet.hidden = true;
      }, 420);
    };

    el("win-settings").addEventListener("click", open);
    el("sheet-close").addEventListener("click", close);
    el("sheet-scrim").addEventListener("click", close);
    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape") {
        if (!sheet.hidden) close();
        closeDropdown();
      }
    });

    const bindNumber = (id, key, cast) => {
      const field = el(id);
      const commit = (rerender) => {
        const raw = cast(field.value);
        // isFinite rather than isNaN: an overflowing entry parses to Infinity,
        // which would be committed and sent straight to the audio engine.
        if (!Number.isFinite(raw)) return;
        if (state.settings[key] === raw && !rerender) return;
        state.settings[key] = raw;
        touchSettings();
        if (rerender) {
          renderSettings();
          flushPersist();
        } else {
          schedulePersist(300);
        }
      };
      // typing saves as you go, so a value is never lost to a missed blur
      field.addEventListener("input", () => commit(false));
      field.addEventListener("change", () => commit(true));
      // ...and a blur re-renders, so a value the cast clamped or refused snaps
      // back to what was actually stored instead of sitting in the field
      // disagreeing with the run that is about to use it.
      field.addEventListener("blur", () => {
        renderSettings();
        flushPersist();
      });
    };
    bindNumber("segment", "segment_size", (v) => parseInt(v, 10));
    bindNumber("overlap", "overlap", (v) =>
      Math.min(OVERLAP_MAX, Math.max(OVERLAP_MIN, parseInt(v, 10)))
    );
    bindNumber("pitch", "pitch_shift", (v) => parseInt(v, 10));
    bindNumber("norm", "normalization", (v) => parseFloat(v));
    bindNumber("amp", "amplification", (v) => parseFloat(v));

    TOGGLES.forEach(({ id, key }) => {
      el(id).addEventListener("click", () => {
        changeSetting(key, !state.settings[key]);
        if (id === "delimit") renderMain();
      });
    });

    // one drawer open at a time, so the panel never turns back into a long list
    const drawers = [...sheet.querySelectorAll(".drawer")];
    drawers.forEach((drawer) => {
      const head = drawer.querySelector(".drawer-head");
      head.addEventListener("click", () => {
        const opening = head.getAttribute("aria-expanded") !== "true";
        drawers.forEach((other) => {
          const on = other === drawer && opening;
          other.querySelector(".drawer-head").setAttribute("aria-expanded", String(on));
          fold(other.querySelector(".fold"), on);
        });
      });
    });

    // The fullness chain is one switch over three settings, all on before it
    // reads as on and all off after a click, so a hand-edited file with one of
    // them on shows the half state and a click settles it either way.
    el("fullness").addEventListener("click", () => {
      const on = FULLNESS_CHAIN.every((key) => !!state.settings[key]);
      FULLNESS_CHAIN.forEach((key) => {
        state.settings[key] = !on;
      });
      touchSettings();
      renderSettings();
      flushPersist();
    });

    el("out-browse").addEventListener("click", async () => {
      const bridge = api();
      if (!bridge) return;
      try {
        const res = await bridge.pick_folder();
        if (res && res.error) {
          logLine(res.error, "error");
          return;
        }
        if (res && res.path) {
          state.settings.output_dir = res.path;
          touchSettings();
          renderSettings();
          flushPersist();
        }
      } catch (e) {
        logLine(errText(e), "error");
      }
    });

    el("reset").addEventListener("click", async () => {
      const bridge = api();
      if (!bridge || !bridge.reset_settings) return;
      try {
        const res = await bridge.reset_settings();
        if (!res || !res.settings) {
          logLine("Reset did not return any settings, so nothing was changed", "error");
          return;
        }
        state.settings = res.settings;
        state.stem = res.settings.stem ?? null;
        state.model = state.models.find((m) => m.file === res.settings.model) || state.model;
        alignStem();
        renderSettings();
        renderMain();
        toast("Back to the original settings");
        logLine("Settings back to defaults", "ok");
      } catch (e) {
        logLine(`Could not reset the settings: ${errText(e)}`, "error");
      }
    });
  }

  function wireTopLevel() {
    el("go").addEventListener("click", () => (state.running ? stopRun() : startRun()));
    Player.wire();
    el("track-card").addEventListener("click", pickFile);
    el("track-card").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") {
        ev.preventDefault();
        pickFile();
      }
    });
    el("open-folder-btn").addEventListener("click", async () => {
      const bridge = api();
      if (!bridge || !bridge.open_output) return;
      try {
        const res = await bridge.open_output();
        if (res && res.error) logLine(res.error, "error");
      } catch (e) {
        logLine(errText(e), "error");
      }
    });
    el("log-toggle").addEventListener("click", () => {
      const opening = el("log-toggle").getAttribute("aria-expanded") !== "true";
      el("log-toggle").setAttribute("aria-expanded", String(opening));
      fold(el("log-fold"), opening);
      if (opening) el("log").scrollTop = el("log").scrollHeight;
    });
    el("win-min").addEventListener("click", () => {
      const bridge = api();
      if (bridge && bridge.minimize) bridge.minimize();
    });
    el("win-close").addEventListener("click", () => {
      const bridge = api();
      if (bridge && bridge.close_window) bridge.close_window();
    });

    document.addEventListener("click", closeDropdown);
    wireDropdown("model-field", "model-dd");

    ["dragenter", "dragover"].forEach((type) => {
      window.addEventListener(type, (ev) => {
        ev.preventDefault();
        el("track-card").classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach((type) => {
      window.addEventListener(type, () => el("track-card").classList.remove("dragover"));
    });
    // The drop itself is owned by the Python side, which registers a real drop
    // listener on #track-card. That is the only route that gets a file path:
    // a browser File object has no usable path property, and pywebview injects
    // pywebviewFullPath only for events it dispatches itself.
  }

  function boot() {
    window.Liquid.init({
      palette: DEFAULT_PALETTE,
      easeVar: "--ease",
    });
    setBlobPalette(DEFAULT_PALETTE, DEFAULT_WEIGHTS);
    wireTopLevel();
    wireSettingsSheet();
    void bootstrap();
  }

  window.addEventListener("pagehide", flushPersist);
  window.addEventListener("beforeunload", flushPersist);
  document.addEventListener("visibilitychange", () => document.hidden && flushPersist());


  // The mock bridge installs itself as window.pywebview, so auto-loading it on
  // a missing bridge is a trap: the page boots on fake data, the real bridge
  // arrives moments later, and api() then resolves to the real one. The result
  // was a model list full of files that do not exist while real separations ran
  // underneath. Browser previews now have to ask for it with ?mock.
  const wantsMock = /[?&#]mock\b/.test(location.search + location.hash);

  window.addEventListener("pywebviewready", boot);

  if (window.pywebview && window.pywebview.api) {
    boot();
  } else if (wantsMock) {
    const s = document.createElement("script");
    s.src = `mock.js?${Date.now()}`; // never a stale copy
    s.onload = boot;
    document.head.appendChild(s);
  } else {
    document.addEventListener("DOMContentLoaded", () => {
      setTimeout(() => {
        if (!window.pywebview) {
          logLine("Waiting for the app bridge. For a browser preview, add ?mock to the URL.", "warn");
        }
      }, 1500);
    });
  }
})();
