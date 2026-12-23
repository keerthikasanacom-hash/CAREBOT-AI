import { hospitalsApi } from "../services/api";
import HospitalResults from "../components/HospitalResults";

export default function HospitalLocator() {
  return (
    <div className="max-w-3xl mx-auto px-4 py-10">
      <h1 className="text-2xl font-bold text-slate-900 mb-1">Hospital Locator</h1>
      <p className="text-slate-500 mb-6">Find real hospitals and clinics near you.</p>
      <HospitalResults
        fetchHospitals={(params) => hospitalsApi.list(params)}
        initialCity={localStorage.getItem("carebot_city") || ""}
        onCityChange={(c) => localStorage.setItem("carebot_city", c)}
      />
    </div>
  );
}
