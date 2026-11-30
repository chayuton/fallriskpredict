/* Inference for Keras models exported by export_web_model.py (web_model.json).
   Pure JavaScript, no TensorFlow.js: the maths mirrors webmodel.py, which export_web_model.py
   checks against keras.predict(). Works in a Web Worker, the page and Node (tests). */
(function (root) {
  "use strict";
  const FORMAT = "fallriskpredict-web-model";
  const IDENTITY = new Set(["InputLayer", "Dropout", "SpatialDropout1D", "GaussianNoise", "GaussianDropout",
    "AlphaDropout", "ActivityRegularization"]);
  const RNN = new Set(["GRU", "LSTM", "SimpleRNN"]);
  const PER_STEP = new Set([...IDENTITY, "Dense", "Activation", "BatchNormalization", "LayerNormalization"]);

  // ------------------------------------------------------------------ decoding
  function b64ToFloat32(b64) {
    let bytes;
    if (typeof atob === "function") {
      const s = atob(b64); bytes = new Uint8Array(s.length);
      for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    } else bytes = new Uint8Array(Buffer.from(b64, "base64"));
    const out = new Float32Array(bytes.length / 4), dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    for (let i = 0; i < out.length; i++) out[i] = dv.getFloat32(4 * i, true);
    return out;
  }
  const tensor = (t) => ({ shape: t.shape, data: b64ToFloat32(t.b64) });

  function parseSpec(json) {
    const spec = typeof json === "string" ? JSON.parse(json) : json;
    if (!spec || spec.format !== FORMAT) throw new Error("ไม่ใช่ไฟล์ web_model.json จาก export_web_model.py");
    if (spec.version > 1) throw new Error(`web_model.json version ${spec.version} ใหม่กว่าที่หน้าเว็บรองรับ`);
    const models = spec.models.map((m) => ({
      name: m.name, subjects: m.subjects === null || m.subjects === undefined ? null : m.subjects.map(String),
      scaler: m.scaler ? { mean: tensor(m.scaler.mean).data, std: tensor(m.scaler.std).data } : null,
      layers: m.layers.map((L) => {
        const W = {}; for (const [k, v] of Object.entries(L.weights || {})) W[k] = tensor(v);
        return { type: L.type, config: L.config || {}, W };
      }),
    }));
    return { classNames: spec.class_names, positive: spec.positive_classes || [], window: spec.window,
      features: spec.features, models, created: spec.created };
  }

  // ------------------------------------------------------------------ activations
  function erf(x) { // Abramowitz-Stegun 7.1.26 refined (max error ~1.2e-7)
    const s = x < 0 ? -1 : 1; x = Math.abs(x);
    const t = 1 / (1 + 0.5 * x);
    const y = 1 - t * Math.exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 +
      t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return s * y;
  }
  const sig = (x) => 1 / (1 + Math.exp(-x));
  const softplus = (x) => (x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x)));
  const ACT = {
    linear: null, relu: (x) => (x > 0 ? x : 0), relu6: (x) => Math.min(Math.max(x, 0), 6), sigmoid: sig,
    hard_sigmoid: (x) => Math.min(Math.max(x / 6 + 0.5, 0), 1), tanh: Math.tanh,
    elu: (x) => (x > 0 ? x : Math.expm1(x)),
    selu: (x) => 1.0507009873554805 * (x > 0 ? x : 1.6732632423543772 * Math.expm1(x)),
    gelu: (x) => 0.5 * x * (1 + erf(x / Math.SQRT2)), swish: (x) => x * sig(x), silu: (x) => x * sig(x),
    softplus, softsign: (x) => x / (1 + Math.abs(x)), leaky_relu: (x) => (x > 0 ? x : 0.2 * x),
    mish: (x) => x * Math.tanh(softplus(x)),
  };
  function actFn(name) {
    if (!name || name === "linear") return null;
    if (name === "softmax") return "softmax";
    if (!(name in ACT)) throw new Error(`activation ${name} ไม่รองรับ`);
    return ACT[name];
  }
  // apply activation in place on a[off .. off+len)
  function activate(fn, a, off, len) {
    if (!fn) return;
    if (fn === "softmax") {
      let mx = -Infinity; for (let i = 0; i < len; i++) mx = Math.max(mx, a[off + i]);
      let s = 0; for (let i = 0; i < len; i++) { a[off + i] = Math.exp(a[off + i] - mx); s += a[off + i]; }
      for (let i = 0; i < len; i++) a[off + i] /= s;
      return;
    }
    for (let i = 0; i < len; i++) a[off + i] = fn(a[off + i]);
  }

  // out[o .. o+b) = x[xo .. xo+a) . K(a x b) (+ bias)
  function vecMat(x, xo, a, K, b, out, o, bias, bo) {
    if (bias) for (let j = 0; j < b; j++) out[o + j] = bias[bo + j]; else out.fill(0, o, o + b);
    for (let i = 0; i < a; i++) {
      const xi = x[xo + i]; if (xi === 0) continue;
      const r = i * b;
      for (let j = 0; j < b; j++) out[o + j] += xi * K[r + j];
    }
  }

  // ------------------------------------------------------------------ layers on one sample
  // A value is {T, d, data} for a sequence (T x d, row-major) or {T: 0, d, data} for a vector.
  function perStep(layer, v) {
    const { type, config: cfg, W } = layer, T = Math.max(v.T, 1), d = v.d;
    if (IDENTITY.has(type)) return v;
    if (type === "Activation") {
      const out = Float32Array.from(v.data), fn = actFn(cfg.activation);
      for (let t = 0; t < T; t++) activate(fn, out, t * d, d);
      return { T: v.T, d, data: out };
    }
    if (type === "Dense") {
      const K = W.kernel.data, b = W.kernel.shape[1], bias = W.bias ? W.bias.data : null, fn = actFn(cfg.activation);
      const out = new Float32Array(T * b);
      for (let t = 0; t < T; t++) { vecMat(v.data, t * d, d, K, b, out, t * b, bias, 0); activate(fn, out, t * b, b); }
      return { T: v.T, d: b, data: out };
    }
    if (type === "BatchNormalization") {
      const g = W.gamma && W.gamma.data, be = W.beta && W.beta.data, m = W.moving_mean.data, va = W.moving_variance.data;
      const out = new Float32Array(T * d);
      for (let t = 0; t < T; t++) for (let j = 0; j < d; j++) {
        out[t * d + j] = (v.data[t * d + j] - m[j]) / Math.sqrt(va[j] + cfg.epsilon) * (g ? g[j] : 1) + (be ? be[j] : 0);
      }
      return { T: v.T, d, data: out };
    }
    if (type === "LayerNormalization") {
      const g = W.gamma && W.gamma.data, be = W.beta && W.beta.data, out = new Float32Array(T * d);
      for (let t = 0; t < T; t++) {
        let m = 0; for (let j = 0; j < d; j++) m += v.data[t * d + j]; m /= d;
        let s = 0; for (let j = 0; j < d; j++) { const z = v.data[t * d + j] - m; s += z * z; } s /= d;
        const inv = 1 / Math.sqrt(s + cfg.epsilon);
        for (let j = 0; j < d; j++) out[t * d + j] = (v.data[t * d + j] - m) * inv * (g ? g[j] : 1) + (be ? be[j] : 0);
      }
      return { T: v.T, d, data: out };
    }
    throw new Error(`layer ${type} ไม่รองรับ`);
  }

  function gates(type) { return type === "GRU" ? 3 : type === "LSTM" ? 4 : 1; }

  // input projection x.K + input bias for every time step: (T x G*u)
  function rnnInputProj(layer, v) {
    const { type, config: cfg, W } = layer, u = cfg.units, G = gates(type) * u, T = v.T, d = v.d;
    let bias = null;
    if (W.bias) bias = type === "GRU" && cfg.reset_after !== false ? W.bias.data.subarray(0, G) : W.bias.data;
    const out = new Float32Array(T * G);
    for (let t = 0; t < T; t++) vecMat(v.data, t * d, d, W.kernel.data, G, out, t * G, bias, 0);
    return out;
  }

  // run the recurrence over steps given the projected inputs xp (rows at xpOff[k] for step k)
  function rnnRun(layer, xp, rows, scratch) {
    const { type, config: cfg, W } = layer, u = cfg.units, G = gates(type) * u;
    const R = W.recurrent_kernel.data, act = actFn(cfg.activation || "tanh"), ract = actFn(cfg.recurrent_activation || "sigmoid");
    const resetAfter = cfg.reset_after !== false;
    const rb = type === "GRU" && resetAfter && W.bias ? W.bias.data.subarray(G, 2 * G) : null;
    const h = new Float32Array(u), c = new Float32Array(u), hp = scratch.hp.length >= G ? scratch.hp : (scratch.hp = new Float32Array(G));
    const seq = cfg.return_sequences ? new Float32Array(rows.length * u) : null;
    const rh = type === "GRU" && !resetAfter ? new Float32Array(u) : null;
    const T = rows.length;
    for (let k = 0; k < T; k++) {
      const step = cfg.go_backwards ? T - 1 - k : k, xo = rows[step];
      if (type === "GRU") {
        if (resetAfter) {
          vecMat(h, 0, u, R, G, hp, 0, rb, 0);
          for (let j = 0; j < u; j++) {
            const z = ract(xp[xo + j] + hp[j]), r = ract(xp[xo + u + j] + hp[u + j]);
            const a = xp[xo + 2 * u + j] + r * hp[2 * u + j], hh = act ? act(a) : a;
            hp[j] = z; hp[u + j] = hh;   // reuse as temp
          }
          for (let j = 0; j < u; j++) h[j] = hp[j] * h[j] + (1 - hp[j]) * hp[u + j];
        } else {
          // z, r from x.K + h.R[:, :2u]; candidate uses (r*h).R[:, 2u:]
          hp.fill(0, 0, G);
          for (let i = 0; i < u; i++) { const hi = h[i]; if (hi === 0) continue; const ro = i * G; for (let j = 0; j < 2 * u; j++) hp[j] += hi * R[ro + j]; }
          const zz = new Float32Array(u);
          for (let j = 0; j < u; j++) { zz[j] = ract(xp[xo + j] + hp[j]); rh[j] = ract(xp[xo + u + j] + hp[u + j]) * h[j]; }
          for (let j = 0; j < u; j++) hp[2 * u + j] = 0;
          for (let i = 0; i < u; i++) { const ri = rh[i]; if (ri === 0) continue; const ro = i * G + 2 * u; for (let j = 0; j < u; j++) hp[2 * u + j] += ri * R[ro + j]; }
          for (let j = 0; j < u; j++) { const a = xp[xo + 2 * u + j] + hp[2 * u + j], hh = act ? act(a) : a; h[j] = zz[j] * h[j] + (1 - zz[j]) * hh; }
        }
      } else if (type === "LSTM") {
        vecMat(h, 0, u, R, G, hp, 0, null, 0);
        for (let j = 0; j < u; j++) {
          const i = ract(xp[xo + j] + hp[j]), f = ract(xp[xo + u + j] + hp[u + j]);
          const ga = xp[xo + 2 * u + j] + hp[2 * u + j], cc = act ? act(ga) : ga;
          const o = ract(xp[xo + 3 * u + j] + hp[3 * u + j]);
          c[j] = f * c[j] + i * cc; h[j] = o * (act ? act(c[j]) : c[j]);
        }
      } else {
        vecMat(h, 0, u, R, u, hp, 0, null, 0);
        for (let j = 0; j < u; j++) { const a = xp[xo + j] + hp[j]; h[j] = act ? act(a) : a; }
      }
      if (seq) seq.set(h, k * u);
    }
    return seq ? { T, d: u, data: seq } : { T: 0, d: u, data: Float32Array.from(h) };
  }

  function conv1d(layer, v) {
    const { config: cfg, W } = layer, [k, din, dout] = W.kernel.shape, K = W.kernel.data;
    const s = cfg.strides || 1, dil = cfg.dilation_rate || 1, T = v.T;
    let padL = 0, Tp = T;
    if (cfg.padding === "causal") { padL = (k - 1) * dil; Tp = T + padL; }
    else if (cfg.padding === "same") { const tot = Math.max((Math.ceil(T / s) - 1) * s + (k - 1) * dil + 1 - T, 0); padL = Math.floor(tot / 2); Tp = T + tot; }
    const Tout = Math.floor((Tp - (k - 1) * dil - 1) / s) + 1, out = new Float32Array(Tout * dout);
    const bias = W.bias ? W.bias.data : null, fn = actFn(cfg.activation);
    for (let t = 0; t < Tout; t++) {
      if (bias) out.set(bias, t * dout);
      for (let j = 0; j < k; j++) {
        const src = t * s + j * dil - padL; if (src < 0 || src >= T) continue;
        for (let i = 0; i < din; i++) {
          const xi = v.data[src * din + i]; if (xi === 0) continue;
          const ro = (j * din + i) * dout;
          for (let q = 0; q < dout; q++) out[t * dout + q] += xi * K[ro + q];
        }
      }
      activate(fn, out, t * dout, dout);
    }
    return { T: Tout, d: dout, data: out };
  }

  function applyLayer(layer, v, scratch) {
    const type = layer.type;
    if (PER_STEP.has(type)) return perStep(layer, v);
    if (RNN.has(type)) {
      const xp = rnnInputProj(layer, v), G = gates(type) * layer.config.units;
      const rows = Array.from({ length: v.T }, (_, t) => t * G);
      return rnnRun(layer, xp, rows, scratch);
    }
    if (type === "Flatten") return { T: 0, d: Math.max(v.T, 1) * v.d, data: v.data };
    if (type === "GlobalAveragePooling1D" || type === "GlobalMaxPooling1D") {
      const avg = type === "GlobalAveragePooling1D", out = new Float32Array(v.d).fill(avg ? 0 : -Infinity);
      for (let t = 0; t < v.T; t++) for (let j = 0; j < v.d; j++) {
        const x = v.data[t * v.d + j]; out[j] = avg ? out[j] + x / v.T : Math.max(out[j], x);
      }
      return { T: 0, d: v.d, data: out };
    }
    if (type === "Conv1D") return conv1d(layer, v);
    throw new Error(`layer ${type} ไม่รองรับ`);
  }

  // ------------------------------------------------------------------ one video
  /* F: Float32Array (n x f) raw features of consecutive frames of ONE video, row-major.
     Returns Float32Array ((n - window + 1) x K): window i ends at frame i + window - 1. */
  function predictVideo(model, F, n, f, window) {
    if (n < window) return new Float32Array(0);
    // 1) scaler + leading per-time-step layers, once per frame
    let x = F;
    if (model.scaler) {
      x = new Float32Array(n * f); const { mean, std } = model.scaler;
      for (let t = 0; t < n; t++) for (let j = 0; j < f; j++) x[t * f + j] = (F[t * f + j] - mean[j]) / std[j];
    }
    let v = { T: n, d: f, data: x }, li = 0;
    const L = model.layers, scratch = { hp: new Float32Array(1) };
    while (li < L.length && PER_STEP.has(L[li].type)) v = perStep(L[li++], v);
    // 2) first RNN: input projection once per frame, recurrence per window
    let firstRnn = null, xp = null, G = 0;
    if (li < L.length && RNN.has(L[li].type)) { firstRnn = L[li++]; xp = rnnInputProj(firstRnn, v); G = gates(firstRnn.type) * firstRnn.config.units; }
    const nw = n - window + 1;
    let out = null, K = 0;
    const rows = new Array(window);
    for (let w = 0; w < nw; w++) {
      let s;
      if (firstRnn) {
        for (let k = 0; k < window; k++) rows[k] = (w + k) * G;
        s = rnnRun(firstRnn, xp, rows, scratch);
      } else s = { T: window, d: v.d, data: v.data.subarray(w * v.d, (w + window) * v.d) };
      for (let i = li; i < L.length; i++) s = applyLayer(L[i], s, scratch);
      if (!out) { K = s.d * Math.max(s.T, 1); out = new Float32Array(nw * K); }
      out.set(s.data.subarray(0, K), w * K);
    }
    return out;
  }

  function modelForSubject(spec, subject) {
    let def = null;
    for (const m of spec.models) {
      if (m.subjects === null) def = def || m;
      else if (m.subjects.includes(String(subject))) return m;
    }
    return def;
  }

  const api = { FORMAT, parseSpec, predictVideo, modelForSubject, _erf: erf };
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.KerasEngine = api;
})(typeof self !== "undefined" ? self : this);
