import { useEffect, useMemo, useState } from "react";
import { Search, X, Stethoscope, AlertTriangle } from "lucide-react";
import { predictApi, hospitalsApi } from "../services/api";
import RiskBadge from "../components/RiskBadge";
import HospitalResults from "../components/HospitalResults";
import ConditionGuidance from "../components/ConditionGuidance";
import FitWarning from "../components/FitWarning";

export default function Predictor() {
  const [allSymptoms, setAllSymptoms] = useState([]);
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState([]);
  const [age, setAge] = useState("");
  const [sex, setSex] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    predictApi.symptoms().then((res) => setAllSymptoms(res.data.symptoms));
  }, []);

  const filtered = useMemo(() => {
    if (!query) return [];
    const q = query.toLowerCase();
    return allSymptoms
      .filter((s) => s.includes(q.replace(/ /g, "_")) || s.replace(/_/g, " ").includes(q))
      .filter((s) => !selected.includes(s))
      .slice(0, 8);
  }, [query, allSymptoms, selected]);

  const addSymptom = (s) => {
    setSelected((prev) => [...prev, s]);
    setQuery("");
  };

  const removeSymptom = (s) => {
    setSelected((prev) => prev.filter((x) => x !== s));
  };

  const runPrediction = async () => {
    if (selected.length === 0) return;
    setError("");
    setLoading(true);
    setResult(null);
    try {
      const extra = {};
      const ageNum = parseInt(age, 10);
      if (!Number.isNaN(ageNum) && ageNum >= 0 && ageNum <= 120) extra.age = ageNum;
      if (sex) extra.sex = sex;
      const res = await predictApi.predict(selected, extra);
      setResult(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || "Prediction failed. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="max-w-3xl mx-auto px-4 py-10">
      <h1 className="text-2xl font-bold text-slate-900 mb-1">Disease Predictor</h1>
      <p className="text-slate-500 mb-6">
        Select the symptoms you're experiencing to get the top 3 most probable conditions.
      </p>

      <div className="card mb-6">
        <label className="text-sm font-medium text-slate-700 block mb-2">Search symptoms</label>
        <div className="relative">
          <Search className="w-4 h-4 absolute left-3 top-3 text-slate-400" />
          <input
            className="input-field pl-9"
            placeholder="e.g. fever, headache, sore throat..."
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        {filtered.length > 0 && (
          <div className="mt-2 border border-slate-200 rounded-lg divide-y max-h-56 overflow-y-auto">
            {filtered.map((s) => (
              <button
                key={s}
                onClick={() => addSymptom(s)}
                className="w-full text-left px-3 py-2 text-sm hover:bg-brand-50 capitalize"
              >
                {s.replace(/_/g, " ")}
              </button>
            ))}
          </div>
        )}

        {selected.length > 0 && (
          <div className="flex flex-wrap gap-2 mt-4">
            {selected.map((s) => (
              <span
                key={s}
                className="flex items-center gap-1 bg-brand-50 text-brand-700 text-sm px-3 py-1 rounded-full capitalize"
              >
                {s.replace(/_/g, " ")}
                <button onClick={() => removeSymptom(s)}>
                  <X className="w-3.5 h-3.5" />
                </button>
              </span>
            ))}
          </div>
        )}

        <div className="grid grid-cols-2 gap-3 mt-5">
          <div>
            <label className="text-sm font-medium text-slate-700 block mb-1">
              Age <span className="text-slate-400 font-normal">(optional)</span>
            </label>
            <input
              type="number"
              min={0}
              max={120}
              className="input-field"
              placeholder="e.g. 34"
              value={age}
              onChange={(e) => setAge(e.target.value)}
            />
          </div>
          <div>
            <label className="text-sm font-medium text-slate-700 block mb-1">
              Sex <span className="text-slate-400 font-normal">(optional)</span>
            </label>
            <select className="input-field" value={sex} onChange={(e) => setSex(e.target.value)}>
              <option value="">Prefer not to say</option>
              <option value="female">Female</option>
              <option value="male">Male</option>
            </select>
          </div>
        </div>

        <button
          onClick={runPrediction}
          disabled={selected.length === 0 || loading}
          className="btn-primary mt-5 w-full"
        >
          {loading ? "Analyzing..." : "Predict"}
        </button>
        {error && <p className="text-red-600 text-sm mt-3">{error}</p>}
      </div>

      {result && (
        <div className="card">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold">Results</h2>
            <RiskBadge level={result.risk_level} />
          </div>

          <div className="space-y-3 mb-5">
            {result.predictions.map((p, i) => (
              <div key={p.disease} className="flex items-center gap-3">
                <span className="text-sm font-medium w-6 text-slate-400">#{i + 1}</span>
                <div className="flex-1">
                  <div className="flex justify-between text-sm mb-1">
                    <span className="font-medium text-slate-800">{p.disease}</span>
                    <span className="text-slate-500">{p.confidence}%</span>
                  </div>
                  <div className="w-full bg-slate-100 rounded-full h-2">
                    <div
                      className="bg-brand-500 h-2 rounded-full"
                      style={{ width: `${Math.min(p.confidence, 100)}%` }}
                    />
                  </div>
                </div>
              </div>
            ))}
          </div>

          <FitWarning text={result.fit_warning} />

          <div className="border-t border-slate-200 pt-4">
            {result.condition_details?.length > 0 ? (
              <ConditionGuidance key={result.top_prediction} details={result.condition_details} />
            ) : (
              <p className="text-sm text-slate-600">{result.description}</p>
            )}
          </div>

          {/* Where to get care — hospital matched to the predicted condition */}
          {(result.predictions.length > 0 || result.risk_level === "High") && <div className="border-t border-slate-200 pt-4 mt-4">
            <h3 className="font-medium text-slate-800 mb-1 flex items-center gap-1.5">
              <Stethoscope className="w-4 h-4 text-brand-600" />
              Where to get care
            </h3>

            {result.risk_level === "High" && (
              <div className="flex items-start gap-2 text-sm text-red-700 bg-red-50 border border-red-100 rounded-lg p-2.5 mb-3">
                <AlertTriangle className="w-4 h-4 mt-0.5 shrink-0" />
                <span>
                  This assessment is high risk. If symptoms are severe or worsening, seek
                  emergency care right away.
                </span>
              </div>
            )}

            {result.predictions.length > 0 && <p className="text-sm text-slate-600 mb-3">
              For <span className="font-medium">{result.top_prediction}</span>, the most relevant
              department is{" "}
              <span className="font-semibold text-brand-700">{result.recommended_specialty}</span>.
              Search your city or use your location to find real hospitals near you.
            </p>}

            <HospitalResults
              key={result.top_prediction}
              compact
              fetchHospitals={(location) =>
                hospitalsApi.forDisease(result.top_prediction, location, result.risk_level === "High")
              }
              initialCity={localStorage.getItem("carebot_city") || ""}
              onCityChange={(c) => localStorage.setItem("carebot_city", c)}
            />
          </div>}

          <p className="text-xs text-slate-400 mt-5 border-t border-slate-200 pt-3">{result.disclaimer}</p>
        </div>
      )}
    </div>
  );
}
