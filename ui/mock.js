(() => {
  "use strict";

  const wait = (ms) => new Promise((r) => setTimeout(r, ms));

  // A browser-only stand-in for the Python bridge, so ui/index.html can be
  // opened without the app running. It mirrors app.Api's method names and
  // return shapes, which is the point: a drift here means the preview stops
  // exercising what the real app does. It is loaded only with ?mock.
  //
  // The model rows below carry every key engine.list_models() emits, built
  // through one factory so none of them can quietly go missing.

  function makeModel(row) {
    return {
      architecture: "standard",
      loadable: true,
      unsupported_reason: null,
      blendable: true,
      ...row,
    };
  }

  const MODELS = [
    makeModel({
      file: "inst_gaboxFlowersV10.ckpt",
      friendly: "MelBand Roformer | Flowers v10 by Gabox",
      yaml: "inst_gaboxFlowersV10.yaml",
      stems: ["Other", "Vocals"],
      stems_pretty: ["Other", "Vocals"],
      target: "Other",
      size_mb: 466.9,
    }),
    makeModel({
      file: "Karaoke_GaboxV2.ckpt",
      friendly: "MelBand Roformer | Karaoke v2 by Gabox",
      yaml: "karaokegabox.yaml",
      stems: ["Instrumental", "Vocals"],
      stems_pretty: ["Instrumental", "Vocals"],
      target: "Instrumental",
      size_mb: 870.8,
      blendable: false,
    }),
    makeModel({
      file: "Fullness.ckpt",
      friendly: "MelBand Roformer | Fullness",
      yaml: "Fullness.yaml",
      stems: ["Instrumental", "Vocals"],
      stems_pretty: ["Instrumental", "Vocals"],
      target: "Instrumental",
      size_mb: 870.8,
    }),
    makeModel({
      file: "becruily_deux.ckpt",
      friendly: "MelBand Roformer | Deux by Becruily",
      yaml: "config_deux_becruily.yaml",
      stems: ["Vocals", "Instrumental"],
      stems_pretty: ["Vocals", "Instrumental"],
      target: null,
      size_mb: 414.9,
    }),
    makeModel({
      file: "bs_roformer_inst_hyperacev2.ckpt",
      friendly: "BS Roformer | Instrumental HyperACE v2",
      yaml: "bs_roformer_inst_hyperacev2.yaml",
      stems: ["instrument", "vocals"],
      stems_pretty: ["Instrumental", "Vocals"],
      target: "instrument",
      size_mb: 275.4,
      architecture: "hyperace",
    }),
    makeModel({
      file: "bs_leap_xe_inst.ckpt",
      friendly: "BS Roformer | Leap Xe Instrumental",
      yaml: "leap_xe_config_inst.yaml",
      stems: ["other", "vocals"],
      stems_pretty: ["Other", "Vocals"],
      target: "other",
      size_mb: 255.4,
    }),
    makeModel({
      file: "bs_roformer_voc_hyperacev2.ckpt",
      friendly: "BS Roformer | Vocals HyperACE v2",
      yaml: "bs_roformer_voc_hyperacev2.yaml",
      stems: ["vocals", "instrument"],
      stems_pretty: ["Vocals", "Instrumental"],
      target: "vocals",
      size_mb: 275.3,
      blendable: false,
      architecture: "hyperace",
    }),
  ];

  // engine.DEFAULT_SETTINGS, minus the one value that has to be a real path on
  // this machine. Kept as a table rather than sourced from Python because the
  // preview has no bridge to ask; tests/test_model_support.py checks the two
  // lists still carry the same keys.
  const DEFAULT_SETTINGS = {
    model: "inst_gaboxFlowersV10.ckpt",
    stem: "Other",
    override_segment: false,
    segment_size: 4000,
    overlap: 10,
    batch_size: 1,
    pitch_shift: 0,
    gpu: true,
    autocast: true,
    output_format: "FLAC",
    normalization: 1.0,
    amplification: 0.0,
    output_dir: "D:\\Music",
    blend: false,
    delimit: false,
    deep_clean: true,
    vocal_sweep: false,
    repetition_fill: true,
    stem_restore: false,
    glue: true,
    glue_mode: "center",
    hole_fill: true,
    hole_fill_lowrank: false,
    complement_member: true,
    cascade_fold: false,
    loudness_align: true,
    member_tta: "off",
    combine_resolution: "single",
    ensemble_members: 3,
    ensemble_order: [],
    deux_seats: "vocals",
    use_torch_compile: true,
    gpu_first: true,
    cleanup_preset: "full",
    combine_mode: "full",
    // mirrors engine.SETTINGS_VERSION, so the two default key sets match
    settings_version: 5,
  };

  const STORE_KEY = "uvrglow.settings";

  function readStored() {
    let parsed = {};
    try {
      const raw = window.localStorage.getItem(STORE_KEY);
      if (raw) parsed = JSON.parse(raw);
    } catch (e) {
      parsed = {};
    }
    if (!parsed || typeof parsed !== "object") return { ...DEFAULT_SETTINGS };
    // A value left by an older build can be the right key with the wrong type,
    // and the UI reads truthiness, so drop anything that does not match.
    const clean = {};
    for (const [key, value] of Object.entries(parsed)) {
      if (!(key in DEFAULT_SETTINGS)) continue;
      if (typeof value !== typeof DEFAULT_SETTINGS[key]) continue;
      clean[key] = value;
    }
    return { ...DEFAULT_SETTINGS, ...clean };
  }

  function writeStored(next) {
    settings = { ...DEFAULT_SETTINGS, ...next };
    try {
      window.localStorage.setItem(STORE_KEY, JSON.stringify(settings));
    } catch (e) {
      // Preview only, but a silent no-op here means the log claims a save that
      // never happened, so leave it in the console.
      console.warn("preview settings not persisted", e);
    }
    return settings;
  }

  let settings = readStored();
  let running = false;
  let cancelled = false;
  let lastTrack = null;
  let pickCount = 0;

  function mockCover(seed) {
    const size = 320;
    const c = document.createElement("canvas");
    c.width = size; c.height = size;
    const ctx = c.getContext("2d");
    const base = ctx.createLinearGradient(0, 0, size, size);
    base.addColorStop(0, seed % 2 ? "#1b2f6b" : "#241b6b");
    base.addColorStop(0.55, "#0d1836");
    base.addColorStop(1, "#050a1c");
    ctx.fillStyle = base;
    ctx.fillRect(0, 0, size, size);

    const glow = ctx.createRadialGradient(size * 0.72, size * 0.28, 8, size * 0.72, size * 0.28, size * 0.7);
    glow.addColorStop(0, seed % 2 ? "rgba(90,150,255,0.95)" : "rgba(140,110,255,0.9)");
    glow.addColorStop(0.5, "rgba(60,110,220,0.28)");
    glow.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, size, size);

    ctx.globalAlpha = 0.5;
    ctx.strokeStyle = "rgba(180,215,255,0.5)";
    for (let i = 0; i < 34; i++) {
      ctx.beginPath();
      const y = (i / 34) * size;
      ctx.moveTo(0, y);
      ctx.bezierCurveTo(size * 0.3, y - 18, size * 0.7, y + 18, size, y - 6);
      ctx.lineWidth = 1 + (i % 3) * 0.6;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    ctx.fillStyle = "rgba(255,255,255,0.9)";
    ctx.font = "700 34px Segoe UI, sans-serif";
    ctx.fillText(seed % 2 ? "STELLAR" : "MAYONAKA", 22, size - 46);
    ctx.font = "500 15px Segoe UI, sans-serif";
    ctx.fillStyle = "rgba(220,235,255,0.7)";
    ctx.fillText(seed % 2 ? "stellar stellar" : "miki matsubara", 22, size - 24);
    return c.toDataURL("image/png");
  }

  // The keys here are exactly engine.probe_audio's: path, name, title, artist,
  // album, duration, art. A key the backend never sends is a chip that can only
  // ever appear in the preview.
  function makeTrack(path) {
    const name = (path || "D:\\Music\\Miki Matsubara - Mayonaka No Door ~Stay with Me (2008 Remastered).flac").split(/[\\/]/).pop();
    const seed = name.length;
    const isStellar = /stellar/i.test(name);
    return {
      path,
      name,
      title: isStellar ? "Stellar Stellar" : name.replace(/\.flac$/i, ""),
      artist: isStellar ? "Hoshimachi Suisei" : "Miki Matsubara",
      album: isStellar ? "Still Still Stellar" : "Pocket Park (2008 Remastered)",
      duration: isStellar ? 262.4 : 311.72,
      art: mockCover(seed + (isStellar ? 1 : 0)),
    };
  }

  // Wording copied from engine.run_separation's own log lines, and the levels
  // are the bridge's vocabulary (info/warn/error), not the UI's.
  const LOG_SCRIPT = [
    ["Model: MelBand Roformer | Flowers v10 by Gabox", "info"],
    ["Device: cuda", "info"],
    ["Loading weights", "info"],
    ["Successfully loaded mel_band_roformer model", "info"],
    ["Separating", "info"],
    ["Segment: model default / overlap 8 / batch 1 / FLAC", "info"],
  ];

  function sineWav(freq, seconds) {
    const rate = 22050;
    const n = rate * seconds;
    const buf = new DataView(new ArrayBuffer(44 + n * 2));
    const str = (o, s) => [...s].forEach((c, i) => buf.setUint8(o + i, c.charCodeAt(0)));
    str(0, "RIFF"); buf.setUint32(4, 36 + n * 2, true); str(8, "WAVEfmt ");
    buf.setUint32(16, 16, true); buf.setUint16(20, 1, true); buf.setUint16(22, 1, true);
    buf.setUint32(24, rate, true); buf.setUint32(28, rate * 2, true);
    buf.setUint16(32, 2, true); buf.setUint16(34, 16, true); str(36, "data"); buf.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i += 1) buf.setInt16(44 + i * 2, Math.sin((2 * Math.PI * freq * i) / rate) * 6000, true);
    return new Blob([buf], { type: "audio/wav" });
  }

  async function simulate(job) {
    const track = lastTrack || makeTrack(job.input);
    const outputs = [];
    const base = track.name.replace(/\.\w+$/, "");
    for (const [text, level] of LOG_SCRIPT) {
      await wait(320);
      if (cancelled) return;
      window.uvrGlowEvent({ type: "log", text, level });
    }
    // The real feed is a 0..1000 permille of the whole run with total pinned,
    // not a step count. Matching that is what makes the preview exercise the
    // same arithmetic the bar uses.
    const total = 1000;
    for (let i = 0; i <= total; i += 50) {
      await wait(90);
      if (cancelled) return;
      window.uvrGlowEvent({ type: "progress", done: i, total });
      const model = i < 500 ? 1 : 2;
      window.uvrGlowEvent({ type: "activity", text: `Separating - pass ${model}/2 - ${Math.round((i % 500) / 5)}%` });
    }
    if (cancelled) return;
    const stems = job.stem ? [job.stem] : ["Vocals", "Other"];
    for (const stem of stems) {
      window.uvrGlowEvent({ type: "log", text: `Saving ${stem} stem`, level: "info" });
      outputs.push(`${settings.output_dir}\\${stem}_${base}.flac`);
      await wait(260);
      if (cancelled) return;
    }
    running = false;
    cancelled = false;
    window.uvrGlowEvent({ type: "log", text: "Done in 230.4s", level: "info" });
    window.uvrGlowEvent({ type: "done", files: outputs, output_dir: settings.output_dir, elapsed: 230.4, device: "cuda" });
  }

  window.pywebview = {
    api: {
      async get_state() {
        // the same keys app.Api.get_state returns; ?mock&bare is a models folder
        // without the blend's second model or the de-limiter
        const bare = /[?&]bare\b/.test(location.search);
        return {
          models: bare ? MODELS.filter((m) => !m.file.startsWith("bs_leap")) : MODELS,
          settings,
          track: lastTrack,
          blend_missing: bare ? ["BS Roformer | Leap Xe Instrumental"] : [],
          delimit_ready: !bare,
        };
      },
      async pick_file() {
        await wait(180);
        // alternate the three shapes the real dialog can return, so all of the
        // caller's branches are reachable from the preview
        pickCount += 1;
        if (pickCount % 3 === 0) return { cancelled: true };
        if (pickCount % 3 === 1) return { error: "File dialog failed: preview" };
        const track = makeTrack("D:\\Music\\Miki Matsubara - Mayonaka No Door ~Stay with Me (2008 Remastered).flac");
        lastTrack = track;
        return { track };
      },
      async pick_folder() {
        await wait(120);
        return { path: "D:\\Music\\uvr-glow" };
      },
      async start(job) {
        if (running) return { error: "Already running" };
        running = true;
        cancelled = false;
        void simulate(job);
        return { ok: true };
      },
      async player_tracks(paths) {
        // The real app serves files over loopback; the preview makes a short
        // sine per track instead, a different pitch each, so mute and solo are
        // audible.
        const tracks = paths.map((p, i) => ({
          path: p,
          name: p.split(/[\\/]/).pop().replace(/\.\w+$/, ""),
          url: URL.createObjectURL(sineWav(220 * (i + 2), 8)),
        }));
        return { tracks };
      },
      async stop() {
        cancelled = true;
        running = false;
        window.uvrGlowEvent({ type: "stopped" });
        return { ok: true };
      },
      async save_settings(next) {
        return { settings: writeStored(next) };
      },
      async reset_settings() {
        return { settings: writeStored({}) };
      },
      async open_output() {
        return { ok: true };
      },
      async minimize() {
        return { ok: true };
      },
      async close_window() {
        return { ok: true };
      },
    },
  };
})();
