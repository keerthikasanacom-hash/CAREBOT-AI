import { useState } from "react";
import {
  AlertTriangle, Ban, CalendarClock, CheckCircle2, Clock, Home, Info, Leaf, ListChecks, Siren, Stethoscope,
} from "lucide-react";

// How urgent each condition is, as returned by the API (datasets/disease_info.json).
const URGENCY = {
  emergency: {
    icon: Siren,
    title: "Emergency — call your local emergency number now",
    subtitle: "Don't wait to see if it passes, and don't drive yourself.",
    box: "bg-red-600 text-white border-red-700",
    dot: "bg-red-500",
    tab: "Emergency",
  },
  urgent: {
    icon: AlertTriangle,
    title: "See a doctor today",
    subtitle: "Same-day medical care is recommended.",
    box: "bg-orange-50 text-orange-900 border-orange-200",
    dot: "bg-orange-500",
    tab: "See a doctor today",
  },
  soon: {
    icon: CalendarClock,
    title: "Book a doctor's appointment within the next few days",
    subtitle: "Not an emergency, but it should be checked.",
    box: "bg-amber-50 text-amber-900 border-amber-200",
    dot: "bg-amber-400",
    tab: "See a doctor soon",
  },
  self_care: {
    icon: Home,
    title: "Usually manageable at home",
    subtitle: "Follow the steps below and watch for the warning signs.",
    box: "bg-emerald-50 text-emerald-900 border-emerald-200",
    dot: "bg-emerald-500",
    tab: "Home care",
  },
};

const LOW_CONFIDENCE = 40; // percent
const EMERGENCY_ALERT = 25; // percent - matches the backend's risk escalation

function Section({ icon: Icon, title, items, tone = "slate", ordered = false, className = "" }) {
  if (!items?.length) return null;
  const tones = {
    slate: "border-slate-200 bg-white text-slate-700",
    green: "border-emerald-100 bg-emerald-50 text-emerald-900",
    rose: "border-rose-100 bg-rose-50/60 text-rose-900",
    amber: "border-amber-100 bg-amber-50 text-amber-900",
    red: "border-red-200 bg-red-50 text-red-900",
  };
  const List = ordered ? "ol" : "ul";
  return (
    <div className={`rounded-xl border p-4 ${tones[tone]} ${className}`}>
      <h4 className="text-sm font-semibold flex items-center gap-1.5 mb-2">
        <Icon className="w-4 h-4 shrink-0" /> {title}
      </h4>
      <List className={`text-sm space-y-1.5 ${ordered ? "list-decimal" : "list-disc"} pl-5 marker:text-current/60`}>
        {items.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </List>
    </div>
  );
}

/**
 * Structured precautions & care guidance for the top predicted conditions.
 * Props: details = PredictResponse.condition_details (ordered by likelihood)
 */
export default function ConditionGuidance({ details }) {
  const [active, setActive] = useState(0);
  if (!details?.length) return null;

  const d = details[Math.min(active, details.length - 1)];
  const u = URGENCY[d.urgency] || URGENCY.soon;
  const UrgencyIcon = u.icon;
  const isEmergency = d.urgency === "emergency";

  // Alert when the tab being viewed is NOT an emergency but another likely
  // condition is (e.g. top = panic attack, #2 = heart attack at 30%).
  const hiddenEmergency = !isEmergency && details.find(
    (x, i) => i !== active && x.urgency === "emergency" && x.confidence >= EMERGENCY_ALERT
  );

  return (
    <div>
      <h3 className="font-medium text-slate-800 mb-2 flex items-center gap-1.5">
        <ListChecks className="w-4 h-4 text-brand-600" />
        What to do next
      </h3>

      {hiddenEmergency && (
        <button
          type="button"
          onClick={() => setActive(details.indexOf(hiddenEmergency))}
          className="w-full text-left flex items-start gap-2 text-sm text-red-800 bg-red-50 border border-red-200 rounded-lg p-3 mb-3 hover:bg-red-100"
        >
          <Siren className="w-4 h-4 mt-0.5 shrink-0" />
          <span>
            <span className="font-semibold">{hiddenEmergency.disease}</span> ({hiddenEmergency.confidence}%) is also
            possible and can be an emergency. Tap to see its warning signs.
          </span>
        </button>
      )}

      {/* One tab per likely condition */}
      {details.length > 1 && (
        <div className="flex flex-wrap gap-2 mb-3" role="tablist">
          {details.map((x, i) => {
            const ux = URGENCY[x.urgency] || URGENCY.soon;
            return (
              <button
                key={x.disease}
                role="tab"
                aria-selected={i === active}
                onClick={() => setActive(i)}
                className={`text-xs rounded-full border px-3 py-1.5 flex items-center gap-1.5 transition-colors ${
                  i === active
                    ? "border-brand-500 bg-brand-50 text-brand-800 font-medium"
                    : "border-slate-200 text-slate-600 hover:border-slate-300"
                }`}
              >
                <span className={`w-2 h-2 rounded-full ${ux.dot}`} title={ux.tab} />
                {x.disease}
                <span className="text-slate-400">{x.confidence}%</span>
              </button>
            );
          })}
        </div>
      )}

      {/* Urgency */}
      <div className={`rounded-xl border p-4 mb-3 flex items-start gap-3 ${u.box}`}>
        <UrgencyIcon className="w-5 h-5 mt-0.5 shrink-0" />
        <div>
          <p className="font-semibold">{u.title}</p>
          <p className={`text-sm ${isEmergency ? "text-red-50" : "opacity-80"}`}>{u.subtitle}</p>
        </div>
      </div>

      {d.confidence < LOW_CONFIDENCE && (
        <p className="text-xs text-slate-500 flex items-start gap-1.5 mb-3">
          <Info className="w-3.5 h-3.5 mt-0.5 shrink-0" />
          This is one possibility ({d.confidence}% likely), not a diagnosis. Check the other tabs too, and let a
          doctor confirm.
        </p>
      )}

      {/* About */}
      <div className="mb-3">
        <h4 className="text-sm font-semibold text-slate-800">About {d.disease}</h4>
        <p className="text-sm text-slate-600 mt-1">{d.description}</p>
        {d.typical_course && (
          <p className="text-sm text-slate-600 mt-1.5 flex items-start gap-1.5">
            <Clock className="w-4 h-4 mt-0.5 shrink-0 text-slate-400" />
            <span>
              <span className="font-medium text-slate-700">What to expect: </span>
              {d.typical_course}
            </span>
          </p>
        )}
      </div>

      {/* Actions */}
      <div className="grid md:grid-cols-2 gap-3 mb-3">
        <Section
          icon={CheckCircle2}
          title={isEmergency ? "While you wait for help" : "What to do now"}
          items={d.do_now}
          ordered
          tone={isEmergency ? "red" : "slate"}
          className={d.home_remedies?.length || isEmergency ? "" : "md:col-span-2"}
        />
        {isEmergency ? (
          <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-900">
            <h4 className="font-semibold flex items-center gap-1.5 mb-1">
              <Ban className="w-4 h-4" /> No home remedies
            </h4>
            Home care is not appropriate for a possible emergency. Get medical help first.
          </div>
        ) : (
          d.home_remedies?.length > 0 && (
            <div>
              <Section icon={Leaf} title="Home care & comfort" items={d.home_remedies} tone="green" />
              <p className="text-xs text-slate-400 mt-1.5 px-1">
                Supportive measures only — they ease symptoms but don't treat the cause.
              </p>
            </div>
          )
        )}
      </div>

      <Section icon={Ban} title="Avoid" items={d.avoid} tone="rose" className="mb-3" />

      {/* Warning signs */}
      <div className="grid md:grid-cols-2 gap-3">
        <Section icon={Stethoscope} title="See a doctor if" items={d.see_doctor_if} tone="amber" />
        <Section
          icon={Siren}
          title="Get emergency help immediately if"
          items={d.emergency_signs}
          tone="red"
          className={d.see_doctor_if?.length ? "" : "md:col-span-2"}
        />
      </div>
    </div>
  );
}
