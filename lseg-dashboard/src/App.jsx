import { useState } from "react";

function App() {
  const [ticker, setTicker] = useState("MSFT");
  const [prText, setPrText] = useState(
    "Microsoft Corp. announced today that its board of directors declared a quarterly dividend of $0.99 per share, payable to shareholders.",
  );
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const runAnalysis = async (e) => {
    e.preventDefault();
    setLoading(true);
    try {
      const response = await fetch("http://localhost:8000/api/v2/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ticker, pr_text_snippet: prText }),
      });
      const data = await response.json();
      setResult(data);
    } catch (error) {
      alert("Failed to connect to API. Is main.py running?");
    }
    setLoading(false);
  };

  return (
    <div className="min-h-screen p-8 flex flex-col items-center py-12">
      <div className="w-full max-w-4xl bg-slate-800 p-8 rounded-xl shadow-2xl border border-slate-700">
        <div className="flex justify-between items-center mb-8 border-b border-slate-700 pb-4">
          <h1 className="text-3xl font-bold text-blue-400">
            LSEG Data Governance Engine
          </h1>
          <div className="flex items-center gap-2">
            <span className="relative flex h-3 w-3">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-blue-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-3 w-3 bg-blue-500"></span>
            </span>
            <span className="text-sm font-mono text-blue-300">
              GPU VRAM ACTIVE
            </span>
          </div>
        </div>

        <form onSubmit={runAnalysis} className="space-y-4 mb-8">
          <div className="grid grid-cols-4 gap-4">
            <div className="col-span-1">
              <label className="block text-sm font-medium text-slate-400 mb-1">
                Ticker
              </label>
              <input
                type="text"
                value={ticker}
                onChange={(e) => setTicker(e.target.value.toUpperCase())}
                className="w-full bg-slate-900 border border-slate-600 rounded p-3 text-white focus:outline-none focus:border-blue-500"
                required
              />
            </div>
            <div className="col-span-3">
              <label className="block text-sm font-medium text-slate-400 mb-1">
                Ingested PR Document (Unstructured)
              </label>
              <textarea
                rows="3"
                value={prText}
                onChange={(e) => setPrText(e.target.value)}
                className="w-full bg-slate-900 border border-slate-600 rounded p-3 text-white focus:outline-none focus:border-blue-500"
                required
              />
            </div>
          </div>
          <button
            type="submit"
            disabled={loading}
            className="w-full bg-blue-600 hover:bg-blue-500 disabled:bg-slate-600 text-white font-bold py-3 rounded transition-colors"
          >
            {loading ? "Running GPU Inference..." : "Execute Discrepancy Check"}
          </button>
        </form>

        {result && (
          <div
            className={`p-6 rounded-lg border ${result.alert_triggered ? "bg-red-900/20 border-red-500" : "bg-emerald-900/20 border-emerald-500"}`}
          >
            <h2
              className={`text-2xl font-bold mb-1 ${result.alert_triggered ? "text-red-400" : "text-emerald-400"}`}
            >
              {result.alert_triggered
                ? "🚨 CRITICAL ANOMALY DETECTED"
                : "✅ VERIFIED: DATA MATCHES"}
            </h2>
            <p className="text-slate-300 font-mono mb-6">
              Status Code: {result.status_code} | Action:{" "}
              {result.nlp_extraction.action_type}
            </p>

            <div className="grid grid-cols-2 gap-6">
              <div className="bg-slate-900 p-5 rounded border border-slate-700">
                <p className="text-sm text-slate-400 uppercase tracking-wider mb-2">
                  Vendor Feed (Truth)
                </p>
                <pre className="text-emerald-300 font-mono text-lg">
                  {JSON.stringify(result.vendor_truth, null, 2)}
                </pre>
              </div>
              <div className="bg-slate-900 p-5 rounded border border-slate-700">
                <p className="text-sm text-slate-400 uppercase tracking-wider mb-2">
                  NLP PR Extraction
                </p>
                <p className="text-blue-300 font-mono text-2xl mb-2">
                  Value: {result.nlp_extraction.value}
                </p>
                <p className="text-slate-500 font-mono text-sm">
                  Confidence: {result.nlp_extraction.confidence.toFixed(2)}
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
