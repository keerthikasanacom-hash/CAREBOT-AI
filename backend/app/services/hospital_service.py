"""
Hospital Locator Module (Module 6) - real data from OpenStreetMap.

Uses the Nominatim search API (https://nominatim.org/release-docs/latest/api/Search/)
both to geocode the user's city and to find real hospitals/clinics inside a
box around them, with `extratags` for phone, website, emergency department
and medical speciality. No API key is needed.

Why Nominatim and not the Overpass API: Overpass returns richer bulk results
but the free public servers were frequently overloaded in testing (502s and
40s+ responses), while Nominatim answered in ~1s.

Usage policy (https://operations.osmfoundation.org/policies/nominatim/):
identifying User-Agent (set OSM_USER_AGENT in .env, ideally with a contact
URL/email for your deployment), at most 1 request/second (enforced below),
and caching (1 hour, below). For heavy production traffic, run your own
Nominatim instance or use a commercial provider.

Data (c) OpenStreetMap contributors, ODbL - the frontend shows attribution.
Phone numbers, websites and addresses are shown only when OpenStreetMap has
them; nothing is invented.
"""
import json
import math
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from typing import List, Optional, Tuple

USER_AGENT = os.getenv("OSM_USER_AGENT", "CareBot-AI/1.0 (educational healthcare assistant)")
NOMINATIM_URL = os.getenv("NOMINATIM_URL", "https://nominatim.openstreetmap.org/search")
SEARCH_HALF_WIDTHS_KM = [3, 8, 20]   # widen the search box until enough results
MAX_PER_QUERY = 40                    # Nominatim's maximum `limit`
CACHE_TTL_S = 3600
HTTP_TIMEOUT_S = 15

# Name keyword used for a targeted Nominatim query ("heart clinic"), and a
# regex over name + OSM healthcare:speciality to flag a department match.
SPECIALTIES = {
    "Cardiology": ("heart", r"cardiolog\w*|cardiac|cardio|heart"),
    "Pulmonology": ("chest", r"pulmonolog\w*|pneumolog\w*|chest|lung|respiratory|tb|tuberculosis"),
    "Pulmonology / Infectious Disease": ("chest", r"pulmonolog\w*|chest|lung|tb|tuberculosis|infectious\w*"),
    "ENT (Otolaryngology)": ("ENT", r"otolaryngolog\w*|otorhinolaryngolog\w*|ent|e\.n\.t|ent_surgeon"),
    "Gastroenterology": ("gastro", r"gastroenterolog\w*|gastro|digestive|liver|hepatolog\w*"),
    "Neurology": ("neuro", r"neurolog\w*|neuro\w*|brain"),
    "Psychiatry / Mental Health": ("psychiatric", r"psychiatr\w*|psycholog\w*|mental"),
    "Pediatrics": ("children", r"paediatric\w*|pediatric\w*|child|children|children s|kids|neonatolog\w*"),
    "Orthopedics": ("ortho", r"orthopa?edic\w*|ortho|bone"),
    "Rheumatology": ("rheumatology", r"rheumatolog\w*|arthritis"),
    "Hematology": ("blood", r"ha?ematolog\w*|blood"),
    "Infectious Disease": ("infectious", r"infectious\w*|infectiolog\w*"),
    "General Surgery": ("surgical", r"surgery|surgical|general surgery"),
    "Emergency Medicine": (None, r"emergency|trauma|casualty"),
    "General Medicine": (None, r"general|internal|multi[- ]?speciality|multi[- ]?specialty"),
}
# Facilities that are not appropriate referrals for CareBot's conditions.
EXCLUDE_RE = re.compile(
    r"\b(veterinary|vet|animal|pet|dental|dentist\w*|ayurved\w*|homoeopath\w*|homeopath\w*)\b", re.IGNORECASE)
# Single-specialty facilities that should not be suggested for an emergency
# such as a heart attack, even when OSM tags them emergency=yes.
EMERGENCY_EXCLUDE_RE = re.compile(
    r"\b(maternity|matern\w*|eye|netra|fertility|ivf|skin|derma\w*|cosmetic|hair|kidney stones?|dialysis|"
    r"physiotherap\w*|rehab\w*|de-?addiction|psychiatric|mental|nursing home|women'?s|gyna?ec\w*)\b",
    re.IGNORECASE)
FACILITY_TYPES = {"hospital", "clinic", "doctors"}


class HospitalLookupError(Exception):
    """Raised with a user-facing message when a lookup cannot be completed."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Nominatim access: throttled (1 req/s) and cached
# ---------------------------------------------------------------------------
_cache: dict = {}
_cache_lock = threading.Lock()
_rate_lock = threading.Lock()
_last_call = 0.0


def _nominatim(params: dict) -> list:
    key = tuple(sorted(params.items()))
    now = time.time()
    with _cache_lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL_S:
            return hit[1]

    global _last_call
    with _rate_lock:
        wait = 1.05 - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            url = NOMINATIM_URL + "?" + urllib.parse.urlencode({**params, "format": "jsonv2"})
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en"})
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
                result = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise HospitalLookupError(
                "The hospital directory (OpenStreetMap) is unavailable right now. Please try again shortly."
            ) from exc
        finally:
            _last_call = time.time()

    with _cache_lock:
        if len(_cache) > 1000:  # keep memory bounded
            _cache.clear()
        _cache[key] = (now, result)
    return result


def geocode(place: str) -> Tuple[float, float, str]:
    """City/area name -> (lat, lon, display name)."""
    place = " ".join((place or "").split())
    if not place:
        raise HospitalLookupError("Please enter a city or area, or use your current location.", 400)
    results = _nominatim({"q": place, "limit": 1})
    if not results:
        raise HospitalLookupError(f"Couldn't find a place called \"{place}\". Try a nearby city name.", 404)
    r = results[0]
    return float(r["lat"]), float(r["lon"]), r.get("display_name", place)


def resolve_location(city: Optional[str], lat: Optional[float], lon: Optional[float]) -> Tuple[float, float, str]:
    if lat is not None and lon is not None:
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise HospitalLookupError("Invalid coordinates.", 400)
        return lat, lon, "your current location"
    return geocode(city)


# ---------------------------------------------------------------------------
# Parsing + ranking
# ---------------------------------------------------------------------------
def _haversine_km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(a))


def _first(value: Optional[str]) -> Optional[str]:
    """OSM separates multiple values with ';' - keep the first, tidied."""
    if not value:
        return None
    return value.split(";")[0].strip() or None


def _address(addr: dict) -> Optional[str]:
    street = " ".join(p for p in (addr.get("house_number"), addr.get("road")) if p)
    area = addr.get("suburb") or addr.get("neighbourhood") or addr.get("quarter")
    city = addr.get("city") or addr.get("town") or addr.get("village") or addr.get("county")
    parts = []
    for p in (street, area, city, addr.get("postcode")):
        if p and p not in parts:
            parts.append(p)
    return ", ".join(parts) or None


def _parse(item: dict, lat0: float, lon0: float) -> Optional[dict]:
    types = set(str(item.get("type", "")).split(";"))
    if item.get("category") not in ("amenity", "healthcare") or not types & FACILITY_TYPES:
        return None
    tags = item.get("extratags") or {}
    name = _first(item.get("name"))
    specialities = tags.get("healthcare:speciality")
    if not name or EXCLUDE_RE.search(name) or (specialities and EXCLUDE_RE.search(specialities)):
        return None
    lat, lon = float(item["lat"]), float(item["lon"])
    emergency = tags.get("emergency")
    osm_type = item.get("osm_type", "node")
    return {
        "osm_id": f"{osm_type}/{item.get('osm_id')}",
        "name": name,
        "type": "Hospital" if "hospital" in types else "Clinic",
        "address": _address(item.get("address") or {}),
        "phone": _first(tags.get("phone") or tags.get("contact:phone")),
        "website": _first(tags.get("website") or tags.get("contact:website")),
        "emergency": True if emergency == "yes" else False if emergency == "no" else None,
        "specialities": specialities,
        "latitude": lat,
        "longitude": lon,
        "distance_km": round(_haversine_km(lat0, lon0, lat, lon), 1),
        "maps_link": f"https://www.google.com/maps/dir/?api=1&destination={lat},{lon}",
        "osm_link": f"https://www.openstreetmap.org/{osm_type}/{item.get('osm_id')}",
    }


def _matches_specialty(h: dict, specialty: Optional[str]) -> bool:
    if specialty not in SPECIALTIES:
        return False
    text = f"{h['name']} {h.get('specialities') or ''}".replace(";", " ").replace("_", " ").replace("'", " ")
    return re.search(rf"\b(?:{SPECIALTIES[specialty][1]})\b", text, re.IGNORECASE) is not None


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _is_duplicate(h: dict, existing) -> bool:
    """OSM sometimes maps one facility twice (e.g. a node and a building);
    treat the same name within 300 m as the same place."""
    key = _norm_name(h["name"])
    return any(
        _norm_name(o["name"]) == key
        and _haversine_km(h["latitude"], h["longitude"], o["latitude"], o["longitude"]) < 0.3
        for o in existing
    )


def _box_search(query: str, lat: float, lon: float, half_km: float) -> list:
    dlat = half_km / 111.0
    dlon = half_km / (111.0 * max(math.cos(math.radians(lat)), 0.01))
    return _nominatim({
        "q": query, "limit": MAX_PER_QUERY, "bounded": 1, "extratags": 1, "addressdetails": 1,
        "viewbox": f"{lon - dlon:.5f},{lat + dlat:.5f},{lon + dlon:.5f},{lat - dlat:.5f}",
    })


def find_hospitals(
    lat: float,
    lon: float,
    specialty: Optional[str] = None,
    emergency: bool = False,
    limit: int = 8,
) -> List[dict]:
    """Real hospitals/clinics near (lat, lon), best matches first.

    emergency=True: hospitals only; those tagged with an emergency department
    first (facilities tagged emergency=no are dropped).
    Otherwise: hospitals matching `specialty` (by name or OSM speciality),
    then matching clinics, then other hospitals, then other clinics - each
    group sorted by distance.
    """
    keyword = SPECIALTIES.get(specialty or "", (None, None))[0]
    queries = ["hospital"] if emergency else ["hospital", "clinic"]
    if keyword and not emergency:
        queries += [f"{keyword} hospital", f"{keyword} clinic"]

    found: dict = {}
    for half_km in SEARCH_HALF_WIDTHS_KM:
        for q in queries:
            for item in _box_search(q, lat, lon, half_km):
                h = _parse(item, lat, lon)
                if not h or h["osm_id"] in found:
                    continue
                if emergency and (h["type"] != "Hospital" or h["emergency"] is False
                                  or EMERGENCY_EXCLUDE_RE.search(h["name"])):
                    continue
                if _is_duplicate(h, found.values()):
                    continue
                h["department_match"] = _matches_specialty(h, specialty)
                found[h["osm_id"]] = h
        enough = len(found) >= limit
        if specialty and not emergency and keyword:
            enough = enough and sum(h["department_match"] for h in found.values()) >= 3
        if enough:
            break

    def rank(h):
        if emergency:
            group = 0 if h["emergency"] else 1
        elif h["department_match"]:
            group = 0 if h["type"] == "Hospital" else 1
        else:
            group = 2 if h["type"] == "Hospital" else 3
        return (group, h["distance_km"])

    results = sorted(found.values(), key=rank)[:limit]
    for h in results:
        h["department"] = specialty if h["department_match"] else None
    return results
