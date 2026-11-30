/* StockoutZero AI: execute the original Python model in a browser worker. */
const base = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/";
let runtime;
async function initialize() {
  if (!runtime) runtime = (async () => {
    importScripts(base + "pyodide.js");
    const py = await loadPyodide({indexURL: base});
    await py.loadPackage("scipy");
    const response = await fetch(new URL("forecast.py", self.location.href));
    if (!response.ok) throw new Error("Forecast source could not be loaded");
    py.FS.writeFile("forecast.py", await response.text());
    await py.runPythonAsync("import json\nfrom forecast import recommend_reorder");
    return py;
  })().catch(error => { runtime = undefined; throw error; });
  return runtime;
}
self.onmessage = async ({data}) => {
  try {
    const py = await initialize();
    if (data.type === "init") { self.postMessage({type:"ready"}); return; }
    if (data.type !== "estimate") throw new Error("Unknown request");
    py.globals.set("request_json", JSON.stringify(data.payload));
    const result = await py.runPythonAsync(
      "req = json.loads(request_json)\njson.dumps(recommend_reorder(req['observations'], lead_time_days=req['lead_time_days'], on_hand=req['on_hand'], case_pack=req['case_pack']), allow_nan=False)"
    );
    self.postMessage({type:"result", result:JSON.parse(result)});
  } catch (error) {
    self.postMessage({type:"error", message:String(error.message || error)});
  }
};
