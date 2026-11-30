// Helper for tests/test_web_model.py:  node tests/run_engine.js spec.json frames.bin n f subject
// frames.bin = float32 little-endian (n x f). Prints the probabilities as JSON.
const fs = require("fs");
const KE = require("../public/keras-engine.js");
const [specPath, binPath, n, f, subject] = process.argv.slice(2);
const spec = KE.parseSpec(fs.readFileSync(specPath, "utf8"));
const buf = fs.readFileSync(binPath);
const F = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const m = KE.modelForSubject(spec, subject || "");
const t0 = Date.now();
const p = KE.predictVideo(m, F, +n, +f, spec.window);
process.stdout.write(JSON.stringify({ model: m.name, ms: Date.now() - t0, p: Array.from(p) }));
