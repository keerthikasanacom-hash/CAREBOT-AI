import { useState } from "react";
import { Building2, Globe, LocateFixed, MapPin, Phone, Search, Siren, Stethoscope } from "lucide-react";

/**
 * Search box + results for real hospitals (OpenStreetMap data via the backend).
 *
 * Props:
 *   fetchHospitals({ city } | { lat, lon }) -> axios promise of HospitalSearchResponse
 *   initialCity      optional starting value for the city box
 *   onCityChange     optional callback to remember the city
 *   compact          smaller layout for embedding (Predictor page)
 */
export default function HospitalResults({ fetchHospitals, initialCity = "", onCityChange, compact = false }) {
  const [city, setCity] = useState(initialCity);
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const run = async (params) => {
    setLoading(true);
    setError("");
    setData(null);
    try {
      const res = await fetchHospitals(params);
      setData(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || "Couldn't load hospitals. Please try again.");
    } finally {
      setLoading(false);
    }
  };

  const searchCity = (e) => {
    e?.preventDefault();
    if (!city.trim()) {
      setError("Enter a city or area, or use your current location.");
      return;
    }
    onCityChange?.(city.trim());
    run({ city: city.trim() });
  };

  const useMyLocation = () => {
    if (!navigator.geolocation) {
      setError("Location isn't available in this browser. Please type your city instead.");
      return;
    }
    setLoading(true);
    setError("");
    navigator.geolocation.getCurrentPosition(
      (pos) => run({ lat: pos.coords.latitude, lon: pos.coords.longitude }),
      () => {
        setLoading(false);
        setError("Couldn't get your location (permission denied?). Please type your city instead.");
      },
      { timeout: 10000, maximumAge: 300000 }
    );
  };

  const hospitals = data?.hospitals || [];

  return (
    <div>
      <form onSubmit={searchCity} className="flex flex-wrap gap-2 mb-3">
        <div className="relative flex-1 min-w-[12rem]">
          <Search className="w-4 h-4 absolute left-3 top-3 text-slate-400" />
          <input
            className="input-field pl-9"
            placeholder="Your city or area"
            value={city}
            onChange={(e) => setCity(e.target.value)}
          />
        </div>
        <button type="submit" disabled={loading} className="btn-primary shrink-0">
          {loading ? "Searching..." : "Search"}
        </button>
        <button
          type="button"
          onClick={useMyLocation}
          disabled={loading}
          className="btn-secondary shrink-0 flex items-center gap-1.5"
        >
          <LocateFixed className="w-4 h-4" /> Use my location
        </button>
      </form>

      {loading && (
        <p className="text-sm text-slate-500">Looking up real hospitals near you — this can take a few seconds...</p>
      )}
      {error && <p className="text-sm text-red-600">{error}</p>}

      {data && (
        <p className="text-xs text-slate-500 mb-3">
          Near <span className="font-medium">{data.location}</span>
          {data.emergency
            ? " · hospitals with a listed emergency department are shown first"
            : data.specialty
            ? ` · ${data.specialty} matches shown first`
            : ""}
        </p>
      )}

      <div className={compact ? "space-y-2" : "space-y-3"}>
        {hospitals.map((h) => (
          <div
            key={h.osm_link}
            className={`flex items-start justify-between gap-3 border border-slate-200 rounded-lg ${
              compact ? "p-3" : "p-4 bg-white"
            }`}
          >
            <div className="min-w-0">
              <p className="font-medium text-sm text-slate-800 flex items-center gap-1.5">
                <Building2 className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                {h.name}
              </p>
              <div className="flex flex-wrap gap-1.5 mt-1">
                <span className="text-xs bg-slate-100 text-slate-600 px-2 py-0.5 rounded-full">{h.type}</span>
                {h.emergency && (
                  <span className="text-xs bg-red-50 text-red-700 px-2 py-0.5 rounded-full flex items-center gap-1">
                    <Siren className="w-3 h-3" /> Emergency dept.
                  </span>
                )}
                {h.department && (
                  <span className="text-xs bg-brand-50 text-brand-700 px-2 py-0.5 rounded-full flex items-center gap-1">
                    <Stethoscope className="w-3 h-3" /> {h.department}
                  </span>
                )}
              </div>
              <p className="text-xs text-slate-500 flex items-start gap-1 mt-1">
                <MapPin className="w-3 h-3 mt-0.5 shrink-0" />
                <span>
                  {h.address || "Address not listed"} · {h.distance_km} km away
                </span>
              </p>
              {h.phone && (
                <p className="text-xs text-slate-600 flex items-center gap-1 mt-0.5">
                  <Phone className="w-3 h-3" />
                  <a href={`tel:${h.phone.replace(/\s+/g, "")}`} className="hover:underline">
                    {h.phone}
                  </a>
                </p>
              )}
              {h.website && (
                <p className="text-xs flex items-center gap-1 mt-0.5">
                  <Globe className="w-3 h-3 text-slate-400" />
                  <a
                    href={h.website.startsWith("http") ? h.website : `https://${h.website}`}
                    target="_blank"
                    rel="noreferrer"
                    className="text-brand-700 hover:underline truncate"
                  >
                    Website
                  </a>
                </p>
              )}
            </div>
            <a href={h.maps_link} target="_blank" rel="noreferrer" className="btn-secondary text-sm shrink-0">
              Directions
            </a>
          </div>
        ))}
        {data && hospitals.length === 0 && (
          <p className="text-sm text-slate-400">No hospitals found nearby. Try a larger nearby city.</p>
        )}
      </div>

      {data && (
        <p className="text-xs text-slate-400 mt-3">
          {data.attribution}. Details are community-maintained and may be incomplete or out of date — call ahead
          to confirm. In an emergency, call your local emergency number.
        </p>
      )}
    </div>
  );
}
