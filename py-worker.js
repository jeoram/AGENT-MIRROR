// Runs the project's own Python code (app/server.py, src/agent_mirror) in the browser with Pyodide.
// Pyodide 314.0.0 ships scikit-learn 1.8.0, the version the baseline model was saved with.
import { loadPyodide } from "https://cdn.jsdelivr.net/pyodide/v314.0.0/full/pyodide.mjs";

const booting = (async () => {
  const [py, bundle] = await Promise.all([
    loadPyodide({ packages: ["numpy", "scipy", "scikit-learn", "joblib"] }),
    fetch(new URL("bundle.zip", import.meta.url)).then((r) => { if (!r.ok) throw new Error(`bundle.zip: HTTP ${r.status}`); return r.arrayBuffer(); }),
  ]);
  py.unpackArchive(bundle, "zip", { extractDir: "/project" });
  py.runPython(`import sys; sys.path[:0] = ["/project/app", "/project/src"]`);
  const bridge = py.pyimport("browser_api");
  postMessage({ type: "ready" });
  return bridge;
})();
booting.catch((e) => postMessage({ type: "fatal", message: String(e.message || e).trim().split("\n").pop() }));

onmessage = async ({ data: { id, path, body } }) => {
  const bridge = await booting;
  bridge.handle(path, body, (type, status, text) => postMessage({ id, type, status, body: text }));
};
