import { useEffect, useRef, useState } from "react";
import { Bot, RotateCcw, Send, User } from "lucide-react";
import { chatApi } from "../services/api";
import RiskBadge from "../components/RiskBadge";
import ConditionGuidance from "../components/ConditionGuidance";
import FitWarning from "../components/FitWarning";

const QUICK_STARTS = [
  "I have a fever, sore throat and a runny nose",
  "I've had a bad cough and I get out of breath easily",
  "Sharp pain when I breathe in and I'm short of breath",
  "My throat feels tight and my lips are swollen after eating something I'm allergic to",
  "High fever with pain behind my eyes and aching joints",
  "It burns when I pee and I need to go all the time",
];

const GREETING = {
  role: "assistant",
  text:
    "Hi, I'm CareBot. Tell me what symptoms you're experiencing, and I'll ask a few short yes/no " +
    "questions to work out what might be going on.",
};

const REGIONS = ["ear", "eye", "throat", "mouth_or_jaw", "face_or_sinus", "head", "neck", "back", "chest",
  "abdomen", "groin_or_pelvis", "arm_or_shoulder", "leg_or_foot"];

// Mirrors chatbot_service.pretty_feature: 'pain_chest' -> 'chest pain'.
const prettify = (f) => {
  if (f === "pain_behind_the_eyes") return "pain behind the eyes";
  if (f.startsWith("pain_radiates_to_")) return "pain spreading to " + f.slice(17).replace(/_/g, " ");
  if (f.startsWith("pain_") && REGIONS.includes(f.slice(5)))
    return f.slice(5).replace(/_or_/g, " or ").replace(/_/g, " ") + " pain";
  if (f.startsWith("pain_")) return f.slice(5).replace(/_/g, " ") + " pain";
  return f.replace(/_/g, " ");
};

// Minimal **bold** support for bot replies.
function RichText({ text }) {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, i) =>
    part.startsWith("**") && part.endsWith("**") ? <strong key={i}>{part.slice(2, -2)}</strong> : part
  );
}

export default function Assistant() {
  const [messages, setMessages] = useState([GREETING]);
  const [input, setInput] = useState("");
  const [sessionId, setSessionId] = useState(null);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState({ confirmed: [], ruledOut: [], asked: 0, max: 8, quick: [] });
  const bottomRef = useRef(null);
  const resultRef = useRef(null);

  useEffect(() => {
    // A result card is long: show its beginning, not its end.
    const last = messages[messages.length - 1];
    if (last?.prediction && !loading) {
      resultRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      bottomRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, loading]);

  const reset = () => {
    setMessages([GREETING]);
    setSessionId(null);
    setStatus({ confirmed: [], ruledOut: [], asked: 0, max: 8, quick: [] });
    setInput("");
  };

  const send = async (rawText) => {
    const text = (rawText ?? input).trim();
    if (!text || loading) return;
    if (text === "Start a new check") {
      reset();
      return;
    }
    setMessages((prev) => [...prev, { role: "user", text }]);
    setInput("");
    setLoading(true);
    try {
      const { data } = await chatApi.send(text, sessionId);
      setSessionId(data.session_id);
      setStatus({
        confirmed: data.extracted_symptoms || [],
        ruledOut: data.ruled_out_symptoms || [],
        asked: data.questions_asked || 0,
        max: data.max_questions || 8,
        quick: data.quick_replies || [],
        asking: Boolean(data.follow_up_question),
      });
      setMessages((prev) => [...prev, { role: "assistant", text: data.reply, prediction: data.prediction }]);
    } catch {
      setMessages((prev) => [...prev, { role: "assistant", text: "Sorry, something went wrong. Please try again." }]);
      setStatus((s) => ({ ...s, quick: [] }));
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  };

  const isFresh = messages.length === 1;
  const hasSymptoms = status.confirmed.length + status.ruledOut.length > 0;

  return (
    <div className="max-w-2xl mx-auto px-4 py-8 flex flex-col h-[88vh]">
      <div className="flex items-start justify-between gap-3 mb-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900 mb-1">AI Assistant</h1>
          <p className="text-slate-500 text-sm">Describe your symptoms, then answer a few quick questions.</p>
        </div>
        {!isFresh && (
          <button onClick={reset} disabled={loading} className="btn-secondary text-sm flex items-center gap-1.5 shrink-0">
            <RotateCcw className="w-4 h-4" /> New check
          </button>
        )}
      </div>

      {/* What CareBot knows so far */}
      {hasSymptoms && (
        <div className="mb-3 rounded-xl border border-slate-200 bg-white px-4 py-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs text-slate-500 mr-1">Noted:</span>
            {status.confirmed.map((s) => (
              <span key={s} className="text-xs bg-brand-50 text-brand-700 px-2 py-0.5 rounded-full capitalize">
                {prettify(s)}
              </span>
            ))}
            {status.ruledOut.map((s) => (
              <span
                key={s}
                title="You said you don't have this"
                className="text-xs bg-slate-100 text-slate-400 line-through px-2 py-0.5 rounded-full capitalize"
              >
                {prettify(s)}
              </span>
            ))}
          </div>
          {status.asking && (
            <div className="mt-2">
              <div className="flex justify-between text-xs text-slate-400 mb-1">
                <span>
                  Question {status.asked + 1} of up to {status.max}
                </span>
                <span>Answer “Show results now” any time</span>
              </div>
              <div className="h-1.5 rounded-full bg-slate-100">
                <div
                  className="h-1.5 rounded-full bg-brand-500 transition-all"
                  style={{ width: `${((status.asked + 1) / status.max) * 100}%` }}
                />
              </div>
            </div>
          )}
        </div>
      )}

      <div className="flex-1 overflow-y-auto card space-y-4">
        {messages.map((m, i) => (
          <div
            key={i}
            ref={i === messages.length - 1 && m.prediction ? resultRef : null}
            className={`flex gap-2.5 scroll-mt-2 ${m.role === "user" ? "justify-end" : ""}`}
          >
            {m.role === "assistant" && (
              <div className="w-8 h-8 rounded-full bg-brand-100 flex items-center justify-center shrink-0">
                <Bot className="w-4 h-4 text-brand-700" />
              </div>
            )}
            <div className={m.prediction ? "flex-1 min-w-0" : `max-w-[80%] ${m.role === "user" ? "order-first" : ""}`}>
              <div
                className={`rounded-2xl px-4 py-2.5 text-sm whitespace-pre-wrap ${
                  m.role === "user"
                    ? "bg-brand-600 text-white rounded-tr-sm"
                    : "bg-slate-100 text-slate-800 rounded-tl-sm"
                }`}
              >
                <RichText text={m.text} />
              </div>

              {m.prediction && (
                <div className="mt-2 border border-slate-200 rounded-xl p-4 bg-white">
                  <div className="flex items-center justify-between mb-3">
                    <span className="font-semibold text-sm">Possible conditions</span>
                    <RiskBadge level={m.prediction.risk_level} />
                  </div>
                  <FitWarning text={m.prediction.fit_warning} />
                  <ConditionGuidance details={m.prediction.condition_details} />
                </div>
              )}
            </div>
            {m.role === "user" && (
              <div className="w-8 h-8 rounded-full bg-slate-200 flex items-center justify-center shrink-0">
                <User className="w-4 h-4 text-slate-600" />
              </div>
            )}
          </div>
        ))}

        {isFresh && !loading && (
          <div className="pl-10">
            <p className="text-xs text-slate-400 mb-2">Try one of these to get started:</p>
            <div className="flex flex-wrap gap-2">
              {QUICK_STARTS.map((q) => (
                <button
                  key={q}
                  onClick={() => send(q)}
                  className="text-xs text-left border border-slate-200 hover:border-brand-300 hover:bg-brand-50 text-slate-600 rounded-full px-3 py-1.5 transition-colors"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}

        {loading && <div className="text-xs text-slate-400 pl-10">CareBot is thinking...</div>}
        <div ref={bottomRef} />
      </div>

      {/* Tap-to-answer buttons for the current question */}
      {status.quick.length > 0 && !loading && (
        <div className="flex flex-wrap gap-2 mt-3">
          {status.quick.map((q) => (
            <button
              key={q}
              onClick={() => send(q)}
              className={
                q === "Yes" || q === "No"
                  ? "btn-primary text-sm px-5"
                  : "btn-secondary text-sm"
              }
            >
              {q}
            </button>
          ))}
        </div>
      )}

      <div className="flex gap-2 mt-3">
        <textarea
          rows={1}
          className="input-field resize-none"
          placeholder={status.asking ? "Answer, or describe more symptoms..." : "Type your symptoms..."}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
        />
        <button onClick={() => send()} disabled={loading} className="btn-primary px-4" aria-label="Send">
          <Send className="w-4 h-4" />
        </button>
      </div>
      <p className="text-xs text-slate-400 mt-2">
        CareBot asks targeted questions using a model trained on the DDXPlus medical dataset. It runs
        offline and is not a substitute for professional medical advice.
      </p>
    </div>
  );
}
