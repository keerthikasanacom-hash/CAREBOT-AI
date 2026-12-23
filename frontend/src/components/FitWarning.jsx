import { HelpCircle } from "lucide-react";

// Shown when the reported symptoms are unusual for all of the top predicted
// conditions, i.e. the illness may be something the model doesn't know.
export default function FitWarning({ text }) {
  if (!text) return null;
  return (
    <div className="flex items-start gap-2 text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg p-3 mb-4">
      <HelpCircle className="w-4 h-4 mt-0.5 shrink-0" />
      <p>{text}</p>
    </div>
  );
}
