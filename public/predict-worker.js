/* Web Worker: runs the exported Keras model on videos sent by app.js (keras-engine.js). */
"use strict";
importScripts("/keras-engine.js");
let spec = null;

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === "spec") { spec = KerasEngine.parseSpec(m.json); self.postMessage({ type: "ready" }); return; }
    if (m.type === "video") {
      const model = KerasEngine.modelForSubject(spec, m.subject);
      const p = KerasEngine.predictVideo(model, m.data, m.n, m.f, spec.window);
      self.postMessage({ type: "done", id: m.id, model: model.name, p }, [p.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: "error", id: m.id, error: String(err && err.message || err) });
  }
};
