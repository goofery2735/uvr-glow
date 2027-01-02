// Started as amripper's copy; the panel motion here has since changed. Ported from the remote
// (apple-music-remote/client/app.js): the springs, ambient field and glass shader.
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
  const nowMs = () => performance.now();
  const BLOB_COUNT = 5;
  let DEFAULT_PALETTE = ["#8f1a2e", "#47101b", "#6a2a18", "#20202a", "#3e0c17"];
  const DEFAULT_WEIGHTS = [0.42, 0.24, 0.15, 0.11, 0.08];

  const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
  let reducedMotion = motionQuery.matches;
  motionQuery.addEventListener("change", (event) => {
    reducedMotion = event.matches;
    AMBIENT.reduced = event.matches;
    invalidateAmbient();
  });

  const SPRINGS = {
    pop: { response: 0.4, ratio: 0.76 },
    dismiss: { response: 0.27, ratio: 1 },
    press: { response: 0.24, ratio: 0.64 },
    snappy: { response: 0.34, ratio: 0.84 },
    soft: { response: 0.62, ratio: 0.8 },
    spread: { response: 0.5, ratio: 0.76 },
    gather: { response: 0.34, ratio: 1 },
    tail: { response: 0.17, ratio: 0.85 },
    fold: { response: 0.36, ratio: 0.86 },
    sheet: { response: 0.44, ratio: 0.74 },
    item: { response: 0.4, ratio: 0.66 },
    retract: { response: 0.36, ratio: 0.78 },
    icon: { response: 0.36, ratio: 0.58 },
    jelly: { response: 0.42, ratio: 0.42 },
  };

  function stepSpring(x, v, preset, t) {
    const w0 = (Math.PI * 2) / preset.response;
    const z = preset.ratio;
    if (z >= 1) {
      const b = v + w0 * x;
      const e = Math.exp(-w0 * t);
      return [(x + b * t) * e, (b - w0 * (x + b * t)) * e];
    }
    const a = z * w0;
    const wd = w0 * Math.sqrt(1 - z * z);
    const b = (v + a * x) / wd;
    const e = Math.exp(-a * t);
    const c = Math.cos(wd * t);
    const s = Math.sin(wd * t);
    return [e * (x * c + b * s), e * (v * c - (a * b + wd * x) * s)];
  }

  const Motion = {
    live: new Set(),
    raf: 0,
    last: 0,
    wake() {
      if (Motion.raf) return;
      Motion.last = nowMs();
      Motion.raf = requestAnimationFrame(Motion.frame);
    },
    frame(now) {
      Motion.raf = 0;
      const dt = clamp((now - Motion.last) / 1000, 0, 0.1);
      Motion.last = now;
      for (const spring of [...Motion.live]) spring.tick(dt);
      if (Motion.live.size) {
        uploadBackdrop(now, false, true);
        if (!Motion.raf) Motion.raf = requestAnimationFrame(Motion.frame);
        // Frames are measured between rAF stamps. Stamping after this frame's work
        // would eat the elapsed time and stall every spring on a busy phone.
        Motion.last = now;
      }
      if (GLASS.dirty) renderGlass();
    },
  };

  class Spring {
    constructor(value, preset, onChange, onRest, eps = 0.001) {
      this.value = value;
      this.target = value;
      this.velocity = 0;
      this.preset = preset;
      this.onChange = onChange;
      this.onRest = onRest;
      this.eps = eps;
    }

    to(target, velocity, preset) {
      this.target = target;
      if (velocity !== undefined) this.velocity = velocity;
      if (preset) this.preset = preset;
      if (reducedMotion) { this.jump(target); this.onRest?.(this); return this; }
      Motion.live.add(this);
      Motion.wake();
      return this;
    }

    jump(value) {
      this.value = value;
      this.target = value;
      this.velocity = 0;
      Motion.live.delete(this);
      this.onChange?.(value, this);
      return this;
    }

    tick(dt) {
      const [x, v] = stepSpring(this.value - this.target, this.velocity, this.preset, dt);
      this.value = this.target + x;
      this.velocity = v;
      const rest = Math.abs(x) < this.eps && Math.abs(v) < this.eps * 12;
      if (rest) {
        this.value = this.target;
        this.velocity = 0;
        Motion.live.delete(this);
      }
      this.onChange?.(this.value, this);
      if (rest) this.onRest?.(this);
    }
  }


  function bakeCurve(name, cssVar) {
    if (!CSS.supports("animation-timing-function", "linear(0, 1)")) return;
    const root = document.documentElement.style;
    {
      const preset = SPRINGS[name];
      const stepMs = 16;
      const points = [];
      let x = -1;
      let v = 0;
      let quiet = 0;
      while (quiet < 3 && points.length < 90) {
        points.push(1 + x);
        [x, v] = stepSpring(x, v, preset, stepMs / 1000);
        quiet = Math.abs(x) < 0.003 && Math.abs(v) < 0.04 ? quiet + 1 : 0;
      }
      points.push(1);
      root.setProperty(cssVar, `linear(${points.map((p) => p.toFixed(4)).join(",")})`);
    }
  }


  const pressSprings = new WeakMap();
  function pressTo(node, value) {
    let spring = pressSprings.get(node);
    if (!spring) {
      spring = new Spring(1, SPRINGS.press, (v) => node.style.setProperty("--press", v.toFixed(4)));
      pressSprings.set(node, spring);
    }
    spring.to(value);
  }

  function rgbToHsl(r, g, b) {
    r /= 255; g /= 255; b /= 255;
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    const l = (max + min) / 2;
    const d = max - min;
    let h = 0, s = 0;
    if (d > 0.0001) {
      s = d / (1 - Math.abs(2 * l - 1));
      if (max === r) h = ((g - b) / d) % 6;
      else if (max === g) h = (b - r) / d + 2;
      else h = (r - g) / d + 4;
      h = Math.round(h * 60);
      if (h < 0) h += 360;
    }
    return [h, s, l];
  }

  // The field stays dark enough for off-white text on any cover, but keeps real
  // colour variation: glass over a flat field has nothing to bend.
  function fieldCss(r, g, b) {
    let [h, s, l] = rgbToHsl(r, g, b);
    if (s < 0.12) {
      s = 0.07;
      l = clamp(l * 0.5, 0.14, 0.3);
    } else {
      s = clamp(s * 1.05, 0.42, 0.84);
      l = clamp(l * 0.62, 0.2, 0.44);
    }
    return `hsl(${Math.round(h)} ${Math.round(s * 100)}% ${Math.round(l * 100)}%)`;
  }

  function hexToHslTriplet(hex) {
    const m = /^#?([0-9a-f]{6})$/i.exec((hex || "").trim());
    if (!m) return [350, 0.7, 0.5];
    const n = parseInt(m[1], 16);
    return rgbToHsl((n >> 16) & 255, (n >> 8) & 255, n & 255);
  }

  function parseHslCss(css) {
    const m = /^hsl\(\s*(-?\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)%\s+(\d+(?:\.\d+)?)%\s*\)/.exec(css || "");
    if (!m) return null;
    return [((Number(m[1]) % 360) + 360) % 360, clamp(Number(m[2]) / 100, 0, 1), clamp(Number(m[3]) / 100, 0, 1)];
  }

  function hslCss(t, alpha) {
    const h = Math.round(((t[0] % 360) + 360) % 360);
    const s = Math.round(t[1] * 100);
    const l = Math.round(t[2] * 100);
    return alpha === undefined ? `hsl(${h} ${s}% ${l}%)` : `hsla(${h}, ${s}%, ${l}%, ${alpha})`;
  }

  function lerpHsl(a, b, t) {
    let dh = b[0] - a[0];
    if (dh > 180) dh -= 360;
    if (dh < -180) dh += 360;
    return [a[0] + dh * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
  }

  const AMBIENT = {
    canvas: null,
    ctx: null,
    W: 0,
    H: 0,
    dpr: 1,
    blobs: [],
    last: 0,
    raf: 0,
    running: false,
    reduced: false,
    tex: document.createElement("canvas"),
    texCtx: null,
    blurA: document.createElement("canvas"),
    blurACtx: null,
    blurB: document.createElement("canvas"),
    blurBCtx: null,
    layer: document.createElement("canvas"),
    layerCtx: null,
    scene: document.createElement("canvas"),
    sceneCtx: null,
    lastUpload: -1e9,
    drawAt: 0,
    settleUntil: 0,
    glassAt: 0,
    frames: 0,
    fpsAt: 0,
    fps: 0,
    lowPower: false,
    lowFrames: 0,
    goodFrames: 0,
    palette: {
      cur: DEFAULT_PALETTE.map(hexToHslTriplet),
      from: DEFAULT_PALETTE.map(hexToHslTriplet),
      to: DEFAULT_PALETTE.map(hexToHslTriplet),
      weights: DEFAULT_WEIGHTS.slice(),
      wFrom: DEFAULT_WEIGHTS.slice(),
      wTo: DEFAULT_WEIGHTS.slice(),
      started: 0,
      duration: 1700,
    },
  };

  function blobStrength(weight, maxWeight) {
    return clamp(weight / Math.max(maxWeight, 1e-6), 0, 1);
  }

  // Reduced motion paints a static field, so redraws only happen inside a short
  // window after this invalidation (resize, palette swap, artwork change).
  function invalidateAmbient() {
    AMBIENT.drawAt = 0;
    AMBIENT.settleUntil = nowMs() + 1800;
  }

  function resizeAmbient() {
    const c = AMBIENT.canvas;
    if (!c) return;
    AMBIENT.W = window.innerWidth;
    AMBIENT.H = window.innerHeight;
    AMBIENT.dpr = Math.min(AMBIENT.lowPower ? 1 : 1.5, window.devicePixelRatio || 1);
    c.width = Math.round(AMBIENT.W * AMBIENT.dpr);
    c.height = Math.round(AMBIENT.H * AMBIENT.dpr);
    c.style.width = AMBIENT.W + "px";
    c.style.height = AMBIENT.H + "px";
    for (const blob of AMBIENT.blobs) {
      blob.homeX = AMBIENT.W * blob.fx;
      blob.homeY = AMBIENT.H * blob.fy;
    }
    invalidateAmbient();
  }

  function makeBlob(index) {
    const W = AMBIENT.W || 390;
    const H = AMBIENT.H || 844;
    const HOME_X = [0.24, 0.76, 0.16, 0.84, 0.50];
    const HOME_Y = [0.10, 0.88, 0.34, 0.68, 0.50];
    const homeX = W * HOME_X[index % HOME_X.length];
    const homeY = H * HOME_Y[index % HOME_Y.length];
    return {
      homeX,
      homeY,
      fx: HOME_X[index % HOME_X.length],
      fy: HOME_Y[index % HOME_Y.length],
      x: homeX + (Math.random() - 0.5) * W * 0.06,
      y: homeY + (Math.random() - 0.5) * H * 0.05,
      vx: (Math.random() - 0.5) * 24,
      vy: (Math.random() - 0.5) * 24,
      curW: 300,
      curH: 300,
      curO: 0.5,
      sc: 1,
      scV: (Math.random() - 0.5) * 0.06,
      nextKick: nowMs() + Math.random() * 2600,
      index,
    };
  }

  function makeNoiseTile() {
    const size = 128;
    const tile = document.createElement("canvas");
    tile.width = size;
    tile.height = size;
    const tctx = tile.getContext("2d");
    const image = tctx.createImageData(size, size);
    for (let i = 0; i < image.data.length; i += 4) {
      const v = 96 + Math.floor(Math.random() * 64);
      image.data[i] = v;
      image.data[i + 1] = v;
      image.data[i + 2] = v;
      image.data[i + 3] = 255;
    }
    tctx.putImageData(image, 0, 0);
    return tile;
  }

  function initAmbient() {
    AMBIENT.canvas = $("bgCanvas");
    AMBIENT.ctx = AMBIENT.canvas.getContext("2d", { alpha: false });
    AMBIENT.texCtx = AMBIENT.tex.getContext("2d");
    AMBIENT.blurACtx = AMBIENT.blurA.getContext("2d");
    AMBIENT.blurBCtx = AMBIENT.blurB.getContext("2d");
    AMBIENT.layerCtx = AMBIENT.layer.getContext("2d");
    AMBIENT.sceneCtx = AMBIENT.scene.getContext("2d");
    AMBIENT.reduced = reducedMotion;
    // The grain is static, so it lives on a CSS layer instead of being
    // composited over the canvas on every ambient frame.
    const bg = document.querySelector(".bg");
    if (bg && !document.getElementById("noiseLayer")) {
      const layer = document.createElement("div");
      layer.id = "noiseLayer";
      layer.style.cssText =
        "position:fixed;inset:0;z-index:1;pointer-events:none;" +
        "mix-blend-mode:overlay;opacity:0.028;background-repeat:repeat;" +
        "background-size:128px 128px;";
      layer.style.backgroundImage = `url(${makeNoiseTile().toDataURL()})`;
      bg.appendChild(layer);
    }
    resizeAmbient();
    AMBIENT.blobs = Array.from({ length: BLOB_COUNT }, (_, i) => makeBlob(i));
    AMBIENT.palette.cur = DEFAULT_PALETTE.map(hexToHslTriplet);
    AMBIENT.palette.from = AMBIENT.palette.cur.map((x) => x.slice());
    AMBIENT.palette.to = AMBIENT.palette.cur.map((x) => x.slice());
    AMBIENT.palette.weights = DEFAULT_WEIGHTS.slice();
    AMBIENT.palette.wFrom = DEFAULT_WEIGHTS.slice();
    AMBIENT.palette.wTo = DEFAULT_WEIGHTS.slice();
    AMBIENT.last = nowMs();
  }

  function stopAmbient() {
    AMBIENT.running = false;
    if (AMBIENT.raf) cancelAnimationFrame(AMBIENT.raf);
    AMBIENT.raf = 0;
  }

  function setPalette(pal) {
    const colors = (pal && pal.colors && pal.colors.length ? pal.colors : DEFAULT_PALETTE)
      .map((c) => parseHslCss(c) || hexToHslTriplet(c));
    while (colors.length < BLOB_COUNT) colors.push(colors[colors.length % colors.length] || [350, 0.7, 0.5]);
    const weights = (pal && pal.weights && pal.weights.length ? pal.weights : DEFAULT_WEIGHTS).slice(0, BLOB_COUNT);
    while (weights.length < BLOB_COUNT) weights.push(0.05);

    AMBIENT.palette.from = AMBIENT.palette.cur.map((x) => x.slice());
    AMBIENT.palette.to = colors.slice(0, BLOB_COUNT);
    AMBIENT.palette.wFrom = AMBIENT.palette.weights.slice();
    AMBIENT.palette.wTo = weights;
    AMBIENT.palette.started = nowMs();
    AMBIENT.palette.duration = 1700;
    invalidateAmbient();
  }

  function stepAmbient(dt, now) {
    const W = AMBIENT.W;
    const H = AMBIENT.H;
    for (const b of AMBIENT.blobs) {
      if (!AMBIENT.reduced && now >= b.nextKick) {
        const a = Math.random() * Math.PI * 2;
        const k = 10 + Math.random() * 30;
        b.vx += Math.cos(a) * k;
        b.vy += Math.sin(a) * k;
        b.scV += (Math.random() - 0.5) * 0.05;
        b.nextKick = now + 900 + Math.random() * 3600;
      }
      if (!AMBIENT.reduced) {
        b.vx += (Math.random() - 0.5) * 15 * dt;
        b.vy += (Math.random() - 0.5) * 15 * dt;
        b.vx += (b.homeX - b.x) * 0.018 * dt;
        b.vy += (b.homeY - b.y) * 0.024 * dt;
        b.vy += Math.sin(now * 0.00013 + b.index * 1.7) * 3.5 * dt;
        b.vx *= Math.max(0, 1 - 0.42 * dt);
        b.vy *= Math.max(0, 1 - 0.42 * dt);
        const speed = Math.hypot(b.vx, b.vy);
        const cap = 40;
        if (speed > cap) { b.vx *= cap / speed; b.vy *= cap / speed; }
        b.x += b.vx * dt;
        b.y += b.vy * dt;
        b.sc += b.scV * dt;
        if (b.sc > 1.12) { b.sc = 1.12; b.scV = -Math.abs(b.scV); }
        if (b.sc < 0.9) { b.sc = 0.9; b.scV = Math.abs(b.scV); }

        const marginX = b.curW * 0.34;
        const marginY = b.curH * 0.34;
        if (b.x < -marginX) { b.x = -marginX; b.vx = Math.abs(b.vx) * 0.8; }
        if (b.x > W + marginX) { b.x = W + marginX; b.vx = -Math.abs(b.vx) * 0.8; }
        if (b.y < -marginY) { b.y = -marginY; b.vy = Math.abs(b.vy) * 0.8; }
        if (b.y > H + marginY) { b.y = H + marginY; b.vy = -Math.abs(b.vy) * 0.8; }
      }
    }
  }

  function drawAmbient(now, dt) {
    const ctx = AMBIENT.ctx;
    const p = AMBIENT.palette;
    if (!ctx) return;

    const tRaw = p.duration > 0 ? clamp((now - p.started) / p.duration, 0, 1) : 1;
    const t = 1 - Math.pow(1 - tRaw, 3);
    for (let i = 0; i < BLOB_COUNT; i++) {
      p.cur[i] = tRaw >= 1 ? p.to[i].slice() : lerpHsl(p.from[i], p.to[i], t);
      p.weights[i] = p.wFrom[i] + (p.wTo[i] - p.wFrom[i]) * t;
    }

    const maxW = Math.max(...p.weights, 1e-6);
    const maxDim = Math.max(AMBIENT.W, AMBIENT.H);

    ctx.setTransform(AMBIENT.dpr, 0, 0, AMBIENT.dpr, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "#0b0a0d";
    ctx.fillRect(0, 0, AMBIENT.W, AMBIENT.H);

    const base = ctx.createLinearGradient(0, 0, AMBIENT.W, AMBIENT.H);
    base.addColorStop(0, hslCss(p.cur[0], 0.48));
    base.addColorStop(0.52, hslCss(p.cur[2], 0.42));
    base.addColorStop(1, hslCss(p.cur[1], 0.50));
    ctx.fillStyle = base;
    ctx.fillRect(0, 0, AMBIENT.W, AMBIENT.H);

    ctx.globalCompositeOperation = "screen";

    for (let i = 0; i < BLOB_COUNT; i++) {
      const b = AMBIENT.blobs[i];
      const strength = blobStrength(p.weights[i], maxW);
      const targetW = maxDim * (0.55 + 0.50 * Math.pow(strength, 1.2));
      const targetO = 0.65 + 0.32 * Math.pow(strength, 1.1);
      const k = 1 - Math.exp(-dt * 3.0);
      b.curW += (targetW - b.curW) * k;
      b.curH = b.curW;
      b.curO += (targetO - b.curO) * k;

      const radius = b.curW * 0.5;
      const grad = ctx.createRadialGradient(b.x, b.y, 0, b.x, b.y, radius);
      const color = p.cur[i];
      grad.addColorStop(0, hslCss(color, clamp(0.92 * b.curO, 0, 1)));
      grad.addColorStop(0.42, hslCss(color, clamp(0.58 * b.curO, 0, 1)));
      grad.addColorStop(0.72, hslCss(color, clamp(0.22 * b.curO, 0, 1)));
      grad.addColorStop(1, hslCss(color, 0));
      ctx.fillStyle = grad;
      ctx.fillRect(b.x - radius, b.y - radius, radius * 2, radius * 2);
    }

    ctx.globalCompositeOperation = "source-over";
    ctx.fillStyle = "rgba(9, 8, 11, 0.3)";
    ctx.fillRect(0, 0, AMBIENT.W, AMBIENT.H);
  }

  function fitCanvas(canvas, width, height) {
    const w = Math.max(2, Math.round(width));
    const h = Math.max(2, Math.round(height));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    return { w, h };
  }

  const GLASS_VERT = `
    attribute vec2 aPos;
    void main() {
      gl_Position = vec4(aPos, 0.0, 1.0);
    }
  `;

  // Glass pixels are opaque: this is the final picture, not a tint over the page.
  // The reference's 24 px circular lens bends inward without colour fringes.
  // Controls are clear; larger text panels keep frost behind the same lens.
  const GLASS_FRAG = `
    precision highp float;
    uniform sampler2D uTex;
    uniform sampler2D uSharp;
    uniform vec2 uViewport;
    uniform vec2 uOffset;
    uniform vec2 uScale;
    uniform vec2 uScreen;
    uniform float uDpr;
    uniform vec4 uRect;
    uniform vec4 uRect2;
    uniform float uRadius;
    uniform float uRadius2;
    uniform float uLens;
    uniform float uBow;
    uniform float uMerge;
    uniform float uVariant;
    uniform float uClear;
    uniform sampler2D uDock;
    uniform vec4 uDockRect;
    uniform float uInk;
    uniform float uShadow;
    uniform float uGlow;
    uniform vec2 uLight;

    float sdRound(vec2 p, vec2 b, float r) {
      vec2 q = abs(p) - b + r;
      return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
    }

    float smin(float a, float b, float k) {
      float h = max(k - abs(a - b), 0.0) / k;
      return min(a, b) - h * h * k * 0.25;
    }

    float shape(vec2 p) {
      vec2 h = uRect.zw * 0.5;
      vec2 q = p;
      if (uBow != 0.0) {
        // Bend the top edge: strongest mid-span, fading to nothing by the middle of the shape.
        float across = clamp((p.x - uRect.x) / uRect.z * 2.0 - 1.0, -1.0, 1.0);
        float down = clamp(1.0 - (p.y - uRect.y) / max(uRect.w, 1.0) * 2.0, 0.0, 1.0);
        q.y += uBow * (1.0 - across * across) * down * down;
      }
      float d = sdRound(q - uRect.xy - h, h, min(uRadius, min(h.x, h.y)));
      if (uRect2.z > 0.0) {
        vec2 h2 = uRect2.zw * 0.5;
        float d2 = sdRound(p - uRect2.xy - h2, h2, min(uRadius2, min(h2.x, h2.y)));
        d = uMerge > 0.5 ? smin(d, d2, uMerge) : min(d, d2);
      }
      return d;
    }

    float hash(vec2 p) {
      return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
    }

    vec2 toUv(vec2 css) {
      return clamp(vec2(css.x / uScreen.x, 1.0 - css.y / uScreen.y), 0.002, 0.998);
    }

    vec3 frost(vec2 css, float radius, float seed) {
      vec3 sum = vec3(0.0);
      for (int i = 0; i < 8; i++) {
        float f = float(i);
        float a = seed + f * 2.39996;
        float r = radius * sqrt((f + 0.5) / 8.0);
        sum += texture2D(uTex, toUv(css + vec2(cos(a), sin(a)) * r)).rgb;
      }
      return sum / 8.0;
    }

    void main() {
      vec2 frag = vec2(gl_FragCoord.x, uViewport.y - gl_FragCoord.y);
      float d = shape(frag);
      float css = d / uDpr;

      float inside = smoothstep(0.6, -0.6, css);
      float dropped = shape(frag - vec2(0.0, 9.0 * uDpr)) / uDpr;
      float shadow = uShadow * exp(-pow(max(dropped, 0.0) / 17.0, 2.0)) * (1.0 - inside);
      if (inside <= 0.0) {
        gl_FragColor = vec4(0.0, 0.0, 0.0, shadow);
        return;
      }

      float e = 1.5 * uDpr;
      vec2 n = normalize(vec2(
        shape(frag + vec2(e, 0.0)) - shape(frag - vec2(e, 0.0)),
        shape(frag + vec2(0.0, e)) - shape(frag - vec2(0.0, e))
      ) + vec2(0.00001));

      float depth = max(0.0, -css);
      // A selection capsule bends exactly like Apple Music Remote's tab capsule, scaled to
      // its height: Remote's 46 px capsule has a 24 px bend zone and 24 px of bend, so
      // the zone reaches the middle and the bend is about half the height.
      float smallSide = min(uRect.z, uRect.w) / uDpr;
      float capsuleBand = min(24.0, smallSide * 0.5);
      float capsuleAmount = min(24.0, smallSide * 0.52);
      float isCapsule = step(0.0001, uInk);
      float band = mix(24.0, capsuleBand, isCapsule);
      float t = clamp(depth / band, 0.0, 1.0);

      float tin = 1.0 - t;
      float displacement = mix(24.0, capsuleAmount, isCapsule) * (1.0 - sqrt(max(1.0 - tin * tin, 0.0))) * uLens;

      vec2 global = frag / uDpr * uScale + uOffset;
      vec2 sampleAt = global - n * displacement * uScale;
      vec3 color = texture2D(uSharp, toUv(sampleAt)).rgb;
      if (uClear < 0.5) {
        float seed = hash(frag) * 6.2831;
        vec3 blurred = frost(sampleAt, mix(9.0, 24.0, uVariant), seed);
        float frostAmount = mix(0.74, 1.0, uVariant) * mix(0.42, 1.0, smoothstep(0.0, 0.6, t));
        color = mix(color, blurred, frostAmount);
      }
      float luma = dot(color, vec3(0.299, 0.587, 0.114));
      color = clamp(mix(vec3(luma), color, 1.5), 0.0, 1.0);

      // Clear stays bright unless the backdrop would swallow icons; regular carries text.
      vec3 clearTone = color * mix(1.1, 0.68, smoothstep(0.42, 0.88, luma)) + 0.018;
      vec3 regularTone = mix(color, vec3(0.05, 0.047, 0.06), 0.44 + 0.3 * smoothstep(0.22, 0.72, luma));
      color = mix(clearTone, regularTone, uVariant);
      vec3 liquidTone = mix(color, vec3(0.05, 0.047, 0.06), 0.18 + 0.2 * smoothstep(0.5, 0.92, luma));
      color = mix(color, liquidTone, uClear);

      // The speed/pitch capsule bends a copy of its own track and labels (painted into
      // uDock) the way Apple Music Remote's tab capsule does; the real ones are cut out.
      if (uInk > 0.0) {
        vec2 du = (sampleAt - uDockRect.xy) / uDockRect.zw;
        if (du.x > 0.0 && du.x < 1.0 && du.y > 0.0 && du.y < 1.0) {
          vec4 ink = texture2D(uDock, vec2(du.x, 1.0 - du.y));
          color = mix(color, ink.rgb, ink.a * uInk);
        }
      }

      vec2 lightDir = normalize(uLight);
      float lit = dot(n, lightDir);
      float rim = exp(-depth / 1.15);
      float bevel = exp(-depth / 6.0);
      float specular = rim * (0.13 + 0.92 * pow(max(lit, 0.0), 2.2)) + rim * 0.44 * pow(max(-lit, 0.0), 2.6);
      float innerLight = bevel * 0.1 * max(lit, 0.0);
      float innerShade = exp(-depth / 10.0) * 0.26 * max(-lit, 0.0);
      float sheen = 0.03 * (1.0 - smoothstep(0.0, 1.0, (frag.y - uRect.y) / max(uRect.w, 1.0)));

      color *= 1.0 - innerShade;
      // No rim shine or bevel light (2026-12-10, uvr-glow only): the user found the
      // bright edges obnoxious. specular and innerLight are still computed so putting
      // them back is one line.
      color += sheen + uGlow * 0.06;
      color += (hash(frag + 3.1) - 0.5) / 180.0;

      gl_FragColor = vec4(color * inside, inside + shadow * (1.0 - inside));
    }
  `;

  // Selection capsule of a segmented switch (amripper's Speed/Pitch). It is drawn on the
  // base surface as one clear liquid shape that bends `canvas`, a copy of the switch's
  // track and labels whose top-left sits at `rect` on screen.
  const CAPSULE = { shape: null, canvas: null, rect: null, el: null };

  class GlassSurface {
    constructor(canvas, maxDpr) {
      this.canvas = canvas;
      this.maxDpr = maxDpr;
      this.gl = null;
      this.program = null;
      this.texture = null;
      this.textureSharp = null;
      this.buffer = null;
      this.loc = {};
      this.hasTexture = false;
      this.hasSharp = false;
      this.hasUnderlay = false;
      this.dpr = 1;
      this.ok = false;
      this.originX = 0;
      this.originY = 0;
      this.scaleX = 1;
      this.scaleY = 1;
      if (!canvas) return;
      canvas.addEventListener("webglcontextlost", (event) => {
        event.preventDefault();
        this.ok = false;
        if (canvas.classList.contains("liquid-base")) document.documentElement.classList.remove("liquid");
      });
      canvas.addEventListener("webglcontextrestored", () => {
        this._init();
        if (this.ok && canvas.classList.contains("liquid-base")) document.documentElement.classList.add("liquid");
        AMBIENT.lastUpload = -1e9;
      });
      this._init();
    }

    _init() {
      const canvas = this.canvas;
      let gl = null;
      try {
        gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false });
      } catch (e) { gl = null; }
      if (!gl) return;
      this.gl = gl;
      this.hasTexture = false;
      this.hasSharp = false;
      this.hasUnderlay = false;

      const compile = (type, source) => {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        if (gl.getShaderParameter(shader, gl.COMPILE_STATUS)) return shader;
        console.warn("glass shader:", gl.getShaderInfoLog(shader));
        return null;
      };
      const vs = compile(gl.VERTEX_SHADER, GLASS_VERT);
      const fs = compile(gl.FRAGMENT_SHADER, GLASS_FRAG);
      if (!vs || !fs) return;
      const program = gl.createProgram();
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return;
      this.program = program;
      gl.useProgram(program);

      this.buffer = gl.createBuffer();
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
      const aPos = gl.getAttribLocation(program, "aPos");
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

      this.loc = {};
      for (const name of ["uTex", "uSharp", "uViewport", "uOffset", "uScale", "uScreen", "uDpr", "uRect", "uRect2", "uRadius", "uRadius2", "uBow", "uLens",
        "uMerge", "uVariant", "uClear", "uDock", "uDockRect", "uInk", "uShadow", "uGlow", "uLight"]) {
        this.loc[name] = gl.getUniformLocation(program, name);
      }

      this.texture = gl.createTexture();
      this.textureSharp = gl.createTexture();
      this.textureUnderlay = gl.createTexture();
      this.textureDock = gl.createTexture();
      this.hasDock = false;
      for (const texture of [this.texture, this.textureSharp, this.textureUnderlay, this.textureDock]) {
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      }
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      this.ok = true;
    }

    // Layout-only sizing, so a transformed parent can never skew the backing store.
    resize() {
      if (!this.ok) return;
      this.dpr = Math.min(this.maxDpr, window.devicePixelRatio || 1);
      const w = Math.round(this.canvas.clientWidth * this.dpr);
      const h = Math.round(this.canvas.clientHeight * this.dpr);
      if (w > 0 && h > 0 && (this.canvas.width !== w || this.canvas.height !== h)) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
    }

    upload(source) {
      if (!this.ok) return;
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      this.hasTexture = true;
    }

    uploadSharp(source) {
      if (!this.ok) return;
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.textureSharp);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      this.hasSharp = true;
    }

    uploadDock(source) {
      if (!this.ok) return;
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.textureDock);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      this.hasDock = true;
    }

    uploadUnderlay(source) {
      if (!this.ok) return;
      const gl = this.gl;
      gl.bindTexture(gl.TEXTURE_2D, this.textureUnderlay);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      this.hasUnderlay = true;
    }

    // Shapes are in screen CSS pixels; originX/Y is the canvas corner on screen.
    draw(shapes, { clear = true, underlay = false } = {}) {
      if (!this.ok || !this.hasTexture) return;
      const gl = this.gl;
      const canvas = this.canvas;
      const d = this.dpr;
      const ox = this.originX;
      const oy = this.originY;
      gl.viewport(0, 0, canvas.width, canvas.height);
      gl.disable(gl.SCISSOR_TEST);
      if (clear) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      if (!shapes.length) return;
      gl.useProgram(this.program);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.texture);
      gl.uniform1i(this.loc.uTex, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, underlay && this.hasUnderlay ? this.textureUnderlay : this.hasSharp ? this.textureSharp : this.texture);
      gl.uniform1i(this.loc.uSharp, 1);
      gl.activeTexture(gl.TEXTURE2);
      gl.bindTexture(gl.TEXTURE_2D, this.hasDock ? this.textureDock : this.texture);
      gl.uniform1i(this.loc.uDock, 2);
      const ink = CAPSULE.rect;
      gl.uniform4f(this.loc.uDockRect, ink ? ink.x : 0, ink ? ink.y : 0, ink ? ink.w : 1, ink ? ink.h : 1);
      gl.activeTexture(gl.TEXTURE0);
      gl.uniform2f(this.loc.uViewport, canvas.width, canvas.height);
      gl.uniform2f(this.loc.uOffset, ox, oy);
      gl.uniform2f(this.loc.uScale, this.scaleX, this.scaleY);
      gl.uniform2f(this.loc.uScreen, innerWidth, innerHeight);
      gl.uniform1f(this.loc.uDpr, d);
      gl.uniform2f(this.loc.uLight, GLASS.light.x, GLASS.light.y);

      gl.enable(gl.SCISSOR_TEST);
      for (const s of shapes) {
        const pad = (s.shadow || 0) > 0 ? 48 : 3;
        const left = Math.max(s.x - pad, s.clip ? s.clip.left : -Infinity);
        const top = Math.max(s.y - pad, s.clip ? s.clip.top : -Infinity);
        const right = Math.min(s.x + s.w + pad, s.clip ? s.clip.right : Infinity);
        const bottom = Math.min(s.y + s.h + pad, s.clip ? s.clip.bottom : Infinity);
        if (right <= left || bottom <= top) continue;
        gl.scissor(Math.floor((left - ox) * d), Math.floor(canvas.height - (bottom - oy) * d), Math.ceil((right - left) * d), Math.ceil((bottom - top) * d));
        gl.uniform1f(this.loc.uLens, s.lens ?? 1);
        gl.uniform4f(this.loc.uRect, (s.x - ox) * d, (s.y - oy) * d, s.w * d, s.h * d);
        gl.uniform1f(this.loc.uRadius, s.r * d);
        gl.uniform1f(this.loc.uBow, (s.bow || 0) * d);
        const m = s.merge;
        gl.uniform4f(this.loc.uRect2, m ? (m.x - ox) * d : 0, m ? (m.y - oy) * d : 0, m ? m.w * d : 0, m ? m.h * d : 0);
        gl.uniform1f(this.loc.uRadius2, m ? m.r * d : 0);
        gl.uniform1f(this.loc.uMerge, (s.k || 0) * d);
        gl.uniform1f(this.loc.uVariant, s.variant || 0);
        gl.uniform1f(this.loc.uClear, s.clear || 0);
        gl.uniform1f(this.loc.uInk, this.hasDock && CAPSULE.rect ? (s.ink || 0) : 0);
        gl.uniform1f(this.loc.uShadow, s.shadow ?? 0.34);
        gl.uniform1f(this.loc.uGlow, s.glow || 0);
        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      }
    }
  }


  const GLASS = {
    dirty: true,
    captureBackdrop: true,
    base: null,
    cards: [],
    controls: [],
    controlSelector: "",
    modals: [],
    last: null,
    light: { x: -0.5, y: -0.866, tx: -0.5, ty: -0.866 },
  };

  function uploadBackdrop(now, force, moving = false) {
    if (!force && now - AMBIENT.lastUpload < (moving ? 33 : 100)) return;
    AMBIENT.lastUpload = now;
    if (!AMBIENT.W || !AMBIENT.H || !AMBIENT.texCtx) return;
    GLASS.dirty = true;
    GLASS.captureBackdrop = true;
    const aspect = AMBIENT.H / Math.max(1, AMBIENT.W);
    const width = Math.min(1440, AMBIENT.W * Math.min(1.5, devicePixelRatio || 1));
    const sharp = fitCanvas(AMBIENT.tex, width, width * aspect);
    const scene = AMBIENT.texCtx;
    scene.drawImage(AMBIENT.canvas, 0, 0, sharp.w, sharp.h);

    const blurred = blurBackdrop(AMBIENT.tex);
    if (GLASS.base?.ok) {
      GLASS.base.upload(blurred);
      GLASS.base.uploadSharp(AMBIENT.tex);
    }
  }

  function blurBackdrop(source) {
    const aspect = AMBIENT.H / Math.max(1, AMBIENT.W);
    const softW = 180;
    const softH = Math.max(2, Math.round(softW * aspect));
    const passA = fitCanvas(AMBIENT.blurA, softW, softH);
    const a = AMBIENT.blurACtx;
    a.filter = "blur(2.6px)";
    a.drawImage(source, 0, 0, passA.w, passA.h);
    a.filter = "none";
    const passB = fitCanvas(AMBIENT.blurB, softW, softH);
    const b = AMBIENT.blurBCtx;
    b.filter = "blur(5px)";
    b.drawImage(AMBIENT.blurA, 0, 0, passB.w, passB.h);
    b.filter = "none";

    return AMBIENT.blurB;
  }

  const isShown = (el) => el.getClientRects().length > 0;

  // A popup needs the artwork and text below it, not only the ambient colours.
  // Paint a small copy of the app at texture refresh time. Its own contents stay out.
  function paintPageContent(ctx) {
    ctx.save();
    ctx.scale(AMBIENT.scene.width / innerWidth, AMBIENT.scene.height / innerHeight);
    const visible = (el) => {
      const r = el.getBoundingClientRect();
      return isShown(el) && r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth;
    };
    const prepare = (el) => {
      ctx.save();
      let opacity = 1;
      for (let p = el; p && p !== document.body; p = p.parentElement) {
        const style = getComputedStyle(p);
        opacity *= Number(style.opacity);
        if (style.visibility === "hidden") opacity = 0;
        const r = p.getBoundingClientRect();
        if (/(hidden|clip|auto|scroll)/.test(style.overflowX + style.overflowY)) {
          ctx.beginPath(); ctx.rect(r.left, r.top, r.width, r.height); ctx.clip();
        }
      }
      ctx.globalAlpha = opacity;
    };
    for (const root of document.querySelectorAll(".app, body > .titlebar")) {
      // These are real DOM fills that are not part of the WebGL card canvas.
      for (const el of root.querySelectorAll("button, input, .badge, .chip, .knob, .progress-track, .progress-fill")) {
        if (!visible(el)) continue;
        const style = getComputedStyle(el);
        const r = el.getBoundingClientRect();
        prepare(el);
        ctx.fillStyle = style.backgroundColor;
        ctx.beginPath();
        ctx.roundRect(r.left, r.top, r.width, r.height, Math.min(parseFloat(style.borderTopLeftRadius) || 0, r.width / 2, r.height / 2));
        ctx.fill(); ctx.restore();
      }
      for (const el of root.querySelectorAll("img, canvas")) {
        if (!visible(el) || el.classList.contains("liquid-modal")) continue;
        if (el.tagName === "IMG") {
          if (!el.complete || !el.naturalWidth) continue;
          const url = new URL(el.currentSrc || el.src, location.href);
          if (!["data:", "blob:"].includes(url.protocol) && url.origin !== location.origin && !el.crossOrigin) continue;
        } else if (!el.width || !el.height) continue;
        const r = el.getBoundingClientRect();
        prepare(el);
        ctx.drawImage(el, r.left, r.top, r.width, r.height);
        ctx.restore();
      }
      const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
      const range = document.createRange();
      while (walker.nextNode()) {
        const node = walker.currentNode;
        const el = node.parentElement;
        if (!node.textContent.trim() || !el || !visible(el) || el.closest("svg, script, style")) continue;
        const style = getComputedStyle(el);
        prepare(el);
        ctx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        ctx.fillStyle = style.color;
        ctx.textBaseline = "alphabetic";
        // Use the browser's word positions, including wrapped lines and scroll offsets.
        for (const match of node.textContent.matchAll(/\S+/g)) {
          range.setStart(node, match.index); range.setEnd(node, match.index + match[0].length);
          const r = range.getBoundingClientRect();
          const metrics = ctx.measureText(match[0]);
          const ascent = metrics.fontBoundingBoxAscent ?? parseFloat(style.fontSize) * 0.8;
          const descent = metrics.fontBoundingBoxDescent ?? parseFloat(style.fontSize) * 0.2;
          ctx.fillText(match[0], r.left, r.top + (r.height - ascent - descent) / 2 + ascent);
        }
        ctx.restore();
      }
    }
    ctx.restore();
  }

  function captureLayer(background, surface, rect) {
    const { w, h } = fitCanvas(AMBIENT.layer, AMBIENT.tex.width, AMBIENT.tex.height);
    const ctx = AMBIENT.layerCtx;
    ctx.drawImage(background, 0, 0, w, h);
    if (rect) {
      ctx.drawImage(surface.canvas, rect.left / innerWidth * w, rect.top / innerHeight * h, rect.width / innerWidth * w, rect.height / innerHeight * h);
    } else {
      ctx.drawImage(surface.canvas, 0, 0, w, h);
    }
    surface.uploadUnderlay(AMBIENT.layer);
  }

  function cardShape(card, rect) {
    const grow = card.hover.value * 2;
    return {
      x: rect.left - grow, y: rect.top - grow, w: rect.width + grow * 2, h: rect.height + grow * 2,
      r: card.radius + grow, variant: 1, shadow: 0.3,
    };
  }

  // Controls are small clear glass sitting on the frosted cards. Inside a modal the canvas
  // scales with the panel, so positions are converted back to the panel's layout size.
  function controlShape(control, modal, rect) {
    const r = control.el.getBoundingClientRect();
    const sx = rect ? rect.width / Math.max(1, modal.el.offsetWidth) : 1;
    const sy = rect ? rect.height / Math.max(1, modal.el.offsetHeight) : 1;
    const hover = control.el.disabled ? 0 : control.hover.value;
    let clip = null;
    for (const node of control.scrollers) {
      const style = getComputedStyle(node);
      if (style.overflowX === "visible" && style.overflowY === "visible") continue;
      const bounds = node.getBoundingClientRect();
      clip = clip ? {
        left: Math.max(clip.left, bounds.left), top: Math.max(clip.top, bounds.top),
        right: Math.min(clip.right, bounds.right), bottom: Math.min(clip.bottom, bounds.bottom),
      } : bounds;
    }
    return {
      x: rect ? rect.left + (r.left - rect.left) / sx : r.left,
      y: rect ? rect.top + (r.top - rect.top) / sy : r.top,
      w: r.width / sx,
      h: r.height / sy,
      r: Math.min(control.radius, r.height / sy / 2),
      variant: 0,
      clear: 1,
      lens: (pressSprings.get(control.el)?.value ?? 1) < 0.999 ? 1 : 0.45 + 0.55 * hover,
      shadow: 0,
      glow: hover * 0.9,
      clip: clip && rect ? {
        left: rect.left + (clip.left - rect.left) / sx,
        top: rect.top + (clip.top - rect.top) / sy,
        right: rect.left + (clip.right - rect.left) / sx,
        bottom: rect.top + (clip.bottom - rect.top) / sy,
      } : clip || null,
    };
  }

  function capsuleShape() {
    const c = CAPSULE;
    if (!c.shape || !c.canvas || !c.el) return null;
    // Stay inside any scrolling or clipped parent, like the other controls do.
    let clip = null;
    for (let node = c.el && c.el.parentElement; node && node !== document.body; node = node.parentElement) {
      const style = getComputedStyle(node);
      if (style.overflowX === "visible" && style.overflowY === "visible") continue;
      const b = node.getBoundingClientRect();
      clip = clip ? { left: Math.max(clip.left, b.left), top: Math.max(clip.top, b.top),
        right: Math.min(clip.right, b.right), bottom: Math.min(clip.bottom, b.bottom) } : b;
    }
    // Positions are relative to the switch, so scrolling moves the capsule with it.
    const at = c.el.getBoundingClientRect();
    c.rect = { x: at.left, y: at.top, w: at.width, h: at.height };
    return { ...c.shape, x: at.left + c.shape.x, y: at.top + c.shape.y, clip: clip ? { left: clip.left, top: clip.top, right: clip.right, bottom: clip.bottom } : null };
  }

  // True once the glass can draw a capsule; the switch keeps its flat drop until then.
  function capsuleReady() {
    return !!(GLASS.base && GLASS.base.ok && GLASS.base.hasTexture);
  }

  function setCapsule(el, shape, canvas, rect) {
    CAPSULE.el = el;
    CAPSULE.shape = shape;
    CAPSULE.canvas = canvas;
    CAPSULE.rect = null;
    GLASS.dirty = true;
  }

  function renderGlass() {
    GLASS.dirty = false;
    const modals = GLASS.modals.filter((m) => m.surface.ok && isShown(m.el));
    const capture = GLASS.captureBackdrop || modals.some((m) => !m.surface.hasTexture);
    if (GLASS.base?.ok) {
      const shapes = GLASS.cards.filter((c) => isShown(c.el)).map((c) => cardShape(c, c.el.getBoundingClientRect()));
      GLASS.base.draw(shapes);
      // Capture only the cards before drawing their controls, so a button never
      // samples yesterday's copy of itself or cuts a hole through its parent panel.
      if (capture) captureLayer(AMBIENT.tex, GLASS.base);
      const controls = [];
      for (const control of GLASS.controls) {
        if (!control.modal && isShown(control.el)) controls.push(controlShape(control));
      }
      const capsule = capsuleShape();
      if (capsule) {
        controls.push(capsule);
        GLASS.base.uploadDock(CAPSULE.canvas);
      }
      GLASS.base.draw(controls, { clear: false, underlay: true });
    }
    if (capture && modals.length) {
      const { w, h } = fitCanvas(AMBIENT.scene, AMBIENT.tex.width, AMBIENT.tex.height);
      AMBIENT.sceneCtx.drawImage(AMBIENT.tex, 0, 0, w, h);
      AMBIENT.sceneCtx.drawImage(GLASS.base.canvas, 0, 0, w, h);
      paintPageContent(AMBIENT.sceneCtx);
    }
    for (const modal of modals) {
      const rect = modal.el.getBoundingClientRect();
      if (!rect.width || !rect.height) continue;
      modal.surface.resize();
      modal.surface.originX = rect.left;
      modal.surface.originY = rect.top;
      modal.surface.scaleX = rect.width / Math.max(1, modal.el.offsetWidth);
      modal.surface.scaleY = rect.height / Math.max(1, modal.el.offsetHeight);
      if (capture) {
        const { w, h } = fitCanvas(AMBIENT.layer, AMBIENT.tex.width, AMBIENT.tex.height);
        const ctx = AMBIENT.layerCtx;
        ctx.drawImage(AMBIENT.scene, 0, 0, w, h);
        const scrim = modal.el.parentElement.querySelector(".sheet-scrim") || modal.el.parentElement;
        const style = getComputedStyle(scrim);
        ctx.globalAlpha = Number(style.opacity);
        ctx.fillStyle = style.backgroundColor;
        ctx.fillRect(0, 0, w, h);
        ctx.globalAlpha = 1;
        modal.surface.uploadSharp(AMBIENT.layer);
        modal.surface.upload(blurBackdrop(AMBIENT.layer));
      }
      // The canvas scales with its panel during a morph, so the shape stays at layout size.
      modal.surface.draw([{ x: rect.left, y: rect.top, w: modal.el.offsetWidth, h: modal.el.offsetHeight, r: modal.radius, variant: 1, shadow: 0 }]);
      if (capture) captureLayer(AMBIENT.layer, modal.surface, rect);
      const controls = [];
      for (const control of GLASS.controls) {
        if (control.modal === modal && isShown(control.el)) controls.push(controlShape(control, modal, rect));
      }
      modal.surface.draw(controls, { clear: false, underlay: true });
    }
    GLASS.captureBackdrop = false;
  }

  // Cards reflow without telling anyone, so compare them while the page animates anyway.
  function layoutChanged() {
    const sig = [...GLASS.cards, ...GLASS.controls].map((c) => {
      if (!isShown(c.el)) return "-";
      const r = c.el.getBoundingClientRect();
      return `${r.left | 0},${r.top | 0},${r.width | 0},${r.height | 0}`;
    }).join("|");
    const changed = sig !== GLASS.last;
    GLASS.last = sig;
    return changed;
  }

  function tick(now) {
    if (document.hidden) { AMBIENT.running = false; return; }
    const dt = clamp((now - AMBIENT.last) / 1000, 0, 0.12);
    AMBIENT.last = now;
    stepAmbient(dt, now);
    if (!AMBIENT.reduced || AMBIENT.drawAt === 0 || now < AMBIENT.settleUntil) {
      if (AMBIENT.drawAt === 0 || now - AMBIENT.drawAt > 32) {
        AMBIENT.drawAt = now;
        drawAmbient(now, dt);
      }
    }
    uploadBackdrop(now, false);

    const l = GLASS.light;
    const before = l.x + l.y;
    l.x += (l.tx - l.x) * (1 - Math.exp(-dt * 6));
    l.y += (l.ty - l.y) * (1 - Math.exp(-dt * 6));
    if (Math.abs(l.x + l.y - before) > 0.0005 || layoutChanged()) GLASS.dirty = true;
    if (GLASS.dirty) renderGlass();
    AMBIENT.raf = requestAnimationFrame(tick);
  }

  function resume() {
    if (AMBIENT.running || document.hidden) return;
    AMBIENT.running = true;
    AMBIENT.last = nowMs();
    AMBIENT.raf = requestAnimationFrame(tick);
  }

  // The desktop stand-in for the phone's tilt: the bevel light leans toward the cursor.
  function trackPointer() {
    window.addEventListener("pointermove", (event) => {
      const angle = -2.09 + (event.clientX / Math.max(1, innerWidth) - 0.5) * 0.7;
      GLASS.light.tx = Math.cos(angle);
      GLASS.light.ty = Math.sin(angle);
    }, { passive: true });
  }

  let lastPoint = null;
  const recentPoint = () => (lastPoint && nowMs() - lastPoint.at < 700 ? lastPoint : null);

  function trackPress(selector) {
    let pressed = null;
    document.addEventListener("pointerdown", (event) => {
      const node = event.target.closest?.(selector);
      if (!node || node.disabled) return;
      pressed = node;
      // Pivot on the touch point, so the far edge is what gives.
      const rect = node.getBoundingClientRect();
      node.style.transformOrigin = `${(event.clientX - rect.left).toFixed(1)}px ${(event.clientY - rect.top).toFixed(1)}px`;
      lastPoint = { x: event.clientX, y: event.clientY, at: nowMs() };
      pressTo(node, 0.9);
    }, { passive: true });
    const release = () => {
      if (pressed) pressTo(pressed, 1);
      pressed = null;
    };
    document.addEventListener("pointerup", release, { passive: true });
    document.addEventListener("pointercancel", release, { passive: true });
  }

  function addCard(el) {
    const card = {
      el,
      radius: parseFloat(getComputedStyle(el).borderTopLeftRadius) || 18,
      hover: new Spring(0, SPRINGS.snappy, () => { GLASS.dirty = true; }),
    };
    el.addEventListener("pointerenter", () => card.hover.to(1));
    el.addEventListener("pointerleave", () => card.hover.to(0));
    GLASS.cards.push(card);
  }

  // Controls come and go with the UI, so the list is refreshed instead of fixed at start.
  const knownControls = new WeakSet();
  function refreshControls() {
    if (!GLASS.controlSelector) return;
    GLASS.controls = GLASS.controls.filter((c) => c.el.isConnected);
    document.querySelectorAll(GLASS.controlSelector).forEach((el) => {
      if (knownControls.has(el)) return;
      knownControls.add(el);
      const control = {
        el,
        radius: parseFloat(getComputedStyle(el).borderTopLeftRadius) || 10,
        hover: new Spring(0, SPRINGS.snappy, () => { GLASS.dirty = true; }),
        modal: GLASS.modals.find((m) => m.el.contains(el)) || null,
        scrollers: [...document.querySelectorAll(".sheet-body, .controls-card, .settings-scroll, .content, .row.atmos")].filter(node => node.contains(el)),
      };
      el.addEventListener("pointerenter", () => control.hover.to(1));
      el.addEventListener("pointerleave", () => control.hover.to(0));
      GLASS.controls.push(control);
    });
    GLASS.dirty = true;
  }

  function addModal(el) {
    const canvas = document.createElement("canvas");
    canvas.className = "liquid-modal";
    canvas.setAttribute("aria-hidden", "true");
    el.prepend(canvas);
    GLASS.modals.push({ el, surface: new GlassSurface(canvas, 2), radius: parseFloat(getComputedStyle(el).borderTopLeftRadius) || 18 });
  }

  // Dropdowns only flip an "open" class, so this watches for it and leaves their logic alone.
  // The list pours out of its field with the same liquid flow as the settings sheet (see
  // morph): its edges on their own springs, the outline bending, its shadow following.
  function wireDropdowns() {
    document.querySelectorAll(".dropdown").forEach((root) => {
      const list = root.querySelector(".dd-list");
      const field = root.querySelector(".dd-field");
      if (!list || !field) return;
      let open = false;
      new MutationObserver(() => {
        const now = root.classList.contains("open");
        if (now === open) return;
        open = now;
        // the closed list is scaled down by the stylesheet; the morph owns the transform now
        list.style.transition = "none";
        // Starts as a thin strip along the list's own edge next to the field (under it, or
        // over it when the list opens upward), so it pours away from the field and never
        // covers it on the way.
        const up = root.classList.contains("dd-up");
        const strip = (home) => ({
          left: home.left, right: home.right,
          top: up ? home.bottom - 6 : home.top,
          bottom: up ? home.bottom : home.top + 6,
        });
        morph(list, strip, open);
      }).observe(root, { attributes: true, attributeFilter: ["class"] });
    });
  }

  const lerp = (a, b, t) => a + (b - a) * t;
  const morphs = new WeakMap();

  // Liquid flow for a panel (uvr-glow, 2026-12-10). Each of the four edges is its own
  // spring: the edges on the side it travels toward set off first on a quick spring,
  // the ones behind follow a beat later on a looser one, so the shape pulls out into
  // an oblong on the way and wobbles as it settles. The outline is a clip-path whose
  // edges bulge toward where they are moving, by how fast they move, and its corners
  // are drawn at screen size, so they stay round however much the box is stretched.
  const EDGE_KEYS = ["left", "top", "right", "bottom"];
  const LIQUID_FLOW = {
    lead: { response: 0.44, ratio: 0.74 },
    trail: { response: 0.56, ratio: 0.74 },
    even: { response: 0.5, ratio: 0.72 },
    drain: { response: 0.34, ratio: 0.82 },
    trailDelay: 70,
    bulge: 0.02, // seconds of edge travel the middle of an edge leads its corners by
    sidePoints: 16,
    cornerPoints: 6,
  };

  function liquidOutline(w, h, r, sx, sy, bend) {
    // w x h is the panel's own size; sx/sy its current stretch. Corners are r on screen.
    const rx = Math.min(r / sx, w / 2), ry = Math.min(r / sy, h / 2);
    const pts = [];
    // one even curve: squaring it pinched the sides in and left a point in the middle
    const bell = (u) => Math.sin(Math.PI * u);
    const side = (x0, y0, x1, y1, nx, ny, amount) => {
      const n = LIQUID_FLOW.sidePoints;
      for (let j = 0; j < n; j++) {
        const u = j / n;
        const k = amount * bell(u);
        pts.push([x0 + (x1 - x0) * u + nx * k, y0 + (y1 - y0) * u + ny * k]);
      }
    };
    const arc = (cx, cy, from) => {
      const n = LIQUID_FLOW.cornerPoints;
      for (let j = 0; j < n; j++) {
        const q = ((from + (90 * j) / n) * Math.PI) / 180;
        pts.push([cx + rx * Math.cos(q), cy + ry * Math.sin(q)]);
      }
    };
    // bend.* is in the panel's own pixels, positive = outward
    side(rx, 0, w - rx, 0, 0, -1, bend.top); arc(w - rx, ry, -90);
    side(w, ry, w, h - ry, 1, 0, bend.right); arc(w - rx, h - ry, 0);
    side(w - rx, h, rx, h, 0, 1, bend.bottom); arc(rx, h - ry, 90);
    side(0, h - ry, 0, ry, -1, 0, bend.left); arc(rx, ry, 180);
    return pts;
  }

  // Where the layout puts the panel, read without undoing our transform: offsets ignore
  // transforms, so this is cheap enough to read every frame. The sheet re-centres the
  // panel a moment after it opens; aiming at a stale spot made it land and then jump.
  function layoutRect(panel) {
    const parent = panel.offsetParent;
    const base = parent ? parent.getBoundingClientRect() : { left: 0, top: 0 };
    const left = base.left + panel.offsetLeft, top = base.top + panel.offsetTop;
    const width = panel.offsetWidth, height = panel.offsetHeight;
    return { left, top, right: left + width, bottom: top + height, width, height };
  }

  // The bending outline is a clip-path, and a clip-path cuts the panel's own box-shadow
  // away until it is removed. So a stand-in shadow sits just behind the panel: a dark copy
  // of the same shape, blurred and dropped like the panel's resting shadow
  // (0 10px 30px rgba(0,0,0,0.35)), and it hides the frame the real one is back.
  function liquidShadow(panel) {
    const outer = document.createElement("div");
    outer.className = "liquid-shadow";
    outer.setAttribute("aria-hidden", "true");
    const shape = document.createElement("div");
    outer.appendChild(shape);
    // A popover list sits in the browser's top layer, above everything: its stand-in goes
    // on the page itself, fixed to the window, where it shows above the page but under it.
    const floating = panel.hasAttribute("popover");
    let offset = { x: 0, y: 10 };
    if (floating) {
      outer.style.position = "fixed";
      outer.style.zIndex = "9999";
      document.body.appendChild(outer);
    } else {
      panel.parentElement.insertBefore(outer, panel);
    }
    // Copy the element's own resting drop shadow (its last, outer one), so the stand-in
    // and the real thing look the same at the hand-over.
    const shadow = getComputedStyle(panel).boxShadow || "";
    const outerShadow = shadow.split(/,(?![^(]*\))/).map((x) => x.trim()).filter((x) => x && !x.includes("inset")).pop();
    if (outerShadow) {
      const color = (outerShadow.match(/rgba?\([^)]*\)/) || ["rgba(0, 0, 0, 0.35)"])[0];
      const lengths = outerShadow.replace(color, "").match(/-?[\d.]+px/g) || [];
      const [x = 0, y = 10, blur = 30] = lengths.map(parseFloat);
      outer.style.transform = `translate(${x}px, ${y}px)`;
      offset = { x, y };
      outer.style.filter = `blur(${blur / 2}px)`;
      shape.style.background = color;
    }
    return { outer, shape, floating, offset };
  }

  function morph(panel, source, open) {
    let m = morphs.get(panel);
    if (!m) {
      m = { open: false, timers: [], seed: null, home: null, radius: 0 };
      let queued = false;
      const paint = () => {
        if (queued) return;
        queued = true;
        queueMicrotask(() => {
          queued = false;
          // the last edge's rest cleanup runs before this queued paint, so do not undo it
          if (m.settled) return;
          const e = m.edges;
          if (m.open) {
            const now = layoutRect(panel);
            if (EDGE_KEYS.some((k) => Math.abs(now[k] - m.home[k]) > 0.5)) {
              // Something inside grew or shrank (a drawer) while the shape is still moving.
              // The edge moves with it by as much as it has already travelled, so a panel
              // that is only wobbling stays on its contents instead of chasing them.
              EDGE_KEYS.forEach((k) => {
                const way = m.home[k] - m.seed[k];
                const done = Math.abs(way) < 1 ? 1 : clamp((e[k].value - m.seed[k]) / way, 0, 1);
                e[k].value += (now[k] - m.home[k]) * done;
                if (Motion.live.has(e[k])) e[k].target = now[k];
              });
              m.home = now;
              m.homeArea = now.width * now.height;
            }
          }
          const h = m.home;
          const L = e.left.value, T = e.top.value, R = e.right.value, B = e.bottom.value;
          const w = Math.max(R - L, 2), hh = Math.max(B - T, 2);
          // The panel stays put at its real size and the moving shape is cut out of it,
          // so its text is uncovered, never squashed. Only a bounce past the resting
          // edge stretches it, by the few pixels it takes to fill the shape.
          const boxL = Math.min(L, h.left), boxT = Math.min(T, h.top);
          const sx = (Math.max(R, h.right) - boxL) / h.width;
          const sy = (Math.max(B, h.bottom) - boxT) / h.height;
          // outward bulge from each edge's own speed (px/s on screen -> panel pixels)
          const cap = (v, size) => clamp(v * LIQUID_FLOW.bulge, -size * 0.045, size * 0.045);
          const bend = {
            left: cap(-e.left.velocity, w) / sx,
            right: cap(e.right.velocity, w) / sx,
            top: cap(-e.top.velocity, hh) / sy,
            bottom: cap(e.bottom.velocity, hh) / sy,
          };
          const transform = `translate3d(${(boxL - h.left).toFixed(2)}px, ${(boxT - h.top).toFixed(2)}px, 0) scale(${sx.toFixed(4)}, ${sy.toFixed(4)})`;
          const pts = liquidOutline(w / sx, hh / sy, m.radius, sx, sy, bend)
            .map(([x, y]) => [x + (L - boxL) / sx, y + (T - boxT) / sy]);
          const outline = `polygon(${pts.map(([x, y]) => `${x.toFixed(1)}px ${y.toFixed(1)}px`).join(",")})`;
          panel.style.transformOrigin = "0 0";
          panel.style.transform = transform;
          panel.style.clipPath = outline;
          const sh = m.shadow.shape.style;
          m.shadow.outer.style.display = "block";
          // the stand-in lives in the element's parent, so place it relative to that
          const base = m.shadow.floating ? { left: 0, top: 0 } : m.shadow.outer.parentElement.getBoundingClientRect();
          sh.left = `${h.left - base.left}px`;
          sh.top = `${h.top - base.top}px`;
          sh.width = `${h.width}px`;
          sh.height = `${h.height}px`;
          sh.transform = transform;
          sh.clipPath = outline;
          // A real box-shadow is never drawn under its box. The stand-in is a filled
          // shape, so cut the panel's own outline out of it (after the blur), or a
          // see-through panel shows a dark patch while it moves and lightens as it lands.
          const ox = base.left + m.shadow.offset.x, oy = base.top + m.shadow.offset.y;
          const hole = pts.map(([x, y], i) => `${i ? "L" : "M"}${(boxL + x * sx - ox).toFixed(1)} ${(boxT + y * sy - oy).toFixed(1)}`).join(" ");
          m.shadow.outer.style.clipPath = `path(evenodd, "M-9999 -9999 H9999 V9999 H-9999 Z ${hole} Z")`;
          // fade with how far the shape has grown from the button, so it can bounce at full size
          const grown = clamp((w * hh - m.seedArea) / Math.max(m.homeArea - m.seedArea, 1), 0, 1);
          panel.style.opacity = (m.open ? clamp(grown * 12, 0, 1) : clamp(grown * 8, 0, 1)).toFixed(3);
          m.shadow.outer.style.opacity = panel.style.opacity;
          // What is inside waits until the shape is nearly full size and leaves first, so
          // the moving edge never slices through words. The stylesheet decides who uses it.
          panel.style.setProperty("--reveal", clamp((grown - 0.6) / 0.35, 0, 1).toFixed(3));
          GLASS.dirty = true;
        });
      };
      const rest = () => {
        if (EDGE_KEYS.some((k) => Motion.live.has(m.edges[k]))) return;
        if (m.pending) return;
        m.settled = true;
        m.shadow.outer.style.display = "none";
        panel.style.transform = "";
        panel.style.transformOrigin = "";
        panel.style.clipPath = "";
        panel.style.removeProperty("--reveal");
        // the stylesheet keeps a liquid sheet's panel at opacity 0, so landing leaves it shown
        panel.style.opacity = m.open ? "1" : "";
        GLASS.dirty = true;
      };
      m.edges = Object.fromEntries(EDGE_KEYS.map((k) => [k, new Spring(0, LIQUID_FLOW.even, paint, rest, 0.05)]));
      m.shadow = liquidShadow(panel);
      morphs.set(panel, m);
    }

    m.timers.forEach(clearTimeout);
    m.timers = [];
    m.pending = 0;
    m.settled = false;
    const moving = EDGE_KEYS.some((k) => Motion.live.has(m.edges[k]));
    if (!moving) {
      // measure the panel where the layout puts it, with nothing of ours applied
      m.home = layoutRect(panel);
      m.radius = parseFloat(getComputedStyle(panel).borderTopLeftRadius) || 20;
      // `source` is the control it grows out of, or a function giving the start shape
      // from the panel's resting rect
      const f = typeof source === "function" ? source(m.home) : source.getBoundingClientRect();
      m.seed = { left: f.left, top: f.top, right: f.right, bottom: f.bottom, width: f.right - f.left, height: f.bottom - f.top };
      m.homeArea = m.home.width * m.home.height;
      m.seedArea = m.seed.width * m.seed.height;
      if (open) EDGE_KEYS.forEach((k) => m.edges[k].jump(m.seed[k]));
      else EDGE_KEYS.forEach((k) => m.edges[k].jump(m.home[k]));
    }
    m.open = open;
    const to = () => (open ? m.home : m.seed);
    // which way the middle of the shape is travelling right now
    const cx = (m.edges.left.value + m.edges.right.value) / 2, cy = (m.edges.top.value + m.edges.bottom.value) / 2;
    const aim = to();
    const dx = (aim.left + aim.right) / 2 - cx, dy = (aim.top + aim.bottom) / 2 - cy;
    const dist = Math.hypot(dx, dy);
    const role = (k) => {
      if (!open) return "drain";
      const d = k === "left" || k === "right" ? dx : dy;
      if (dist < 4 || Math.abs(d) < dist * 0.25) return "even";
      const towards = k === "left" ? d < 0 : k === "right" ? d > 0 : k === "top" ? d < 0 : d > 0;
      return towards ? "lead" : "trail";
    };
    EDGE_KEYS.forEach((k) => {
      const kind = role(k);
      const go = () => m.edges[k].to(to()[k], undefined, LIQUID_FLOW[kind]);
      if (kind === "trail" && !reducedMotion) {
        m.pending = (m.pending || 0) + 1;
        m.timers.push(setTimeout(() => { m.pending -= 1; go(); }, LIQUID_FLOW.trailDelay));
      } else go();
    });
  }

  function init({ cards = [], modals = [], controls = [], palette, pressable = "button:not(.dd-field)", easeVar }) {
    if (palette) DEFAULT_PALETTE = palette;
    if (easeVar) bakeCurve("snappy", easeVar);
    bakeCurve("pop", "--ease-pop");
    initAmbient();
    stopAmbient();
    setPalette(null);

    const base = document.createElement("canvas");
    base.className = "liquid-base";
    base.setAttribute("aria-hidden", "true");
    document.querySelector(".bg").appendChild(base);
    GLASS.base = new GlassSurface(base, 2);
    if (GLASS.base.ok) {
      GLASS.base.resize();
      document.documentElement.classList.add("liquid");
      cards.forEach((selector) => document.querySelectorAll(selector).forEach(addCard));
      modals.forEach((selector) => document.querySelectorAll(selector).forEach(addModal));
      GLASS.controlSelector = controls.join(",");
      refreshControls();
      setInterval(refreshControls, 800);
      document.addEventListener("scroll", () => { GLASS.dirty = true; }, { passive: true, capture: true });
    }
    trackPointer();
    trackPress(pressable);
    wireDropdowns();
    window.addEventListener("resize", () => {
      resizeAmbient();
      GLASS.base.resize();
      AMBIENT.lastUpload = -1e9;
      GLASS.dirty = true;
    });
    document.addEventListener("visibilitychange", () => resume());
    resume();
  }

  window.Liquid = {
    setCapsule, capsuleReady, init, setPalette, fieldCss, morph, Spring, SPRINGS,
    rgbToHsl, hexToHslTriplet, parseHslCss,
  };
})();
