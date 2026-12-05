"""PDS4 label parsing (Stage 0 input).

IMPORTANT: PDS4 labels are XML but the exact element names for Sun geometry differ
between instruments / data-processing levels. I could not verify them against real
Chandrayaan-2 labels offline, so the parser searches a list of candidate local names
(namespace-agnostic) and tells you exactly what it could not find. Open one real
label from PRADAN, then edit the candidate lists below (or pass overrides).
"""
import json
import re
import xml.etree.ElementTree as ET
from .types import ImageMeta

SUN_EL_KEYS = ["sun_elevation", "solar_elevation", "sun_elevation_angle", "subsolar_elevation"]
SUN_AZ_KEYS = ["sun_azimuth", "solar_azimuth", "sun_azimuth_angle", "subsolar_azimuth"]
INC_KEYS = ["incidence_angle", "solar_incidence_angle", "sun_incidence_angle"]  # el = 90 - inc
GSD_KEYS = ["pixel_resolution", "spatial_resolution", "pixel_size", "ground_sample_distance", "gsd"]
SENSOR_KEYS = ["instrument_name", "instrument_id", "instrument", "sensor_name"]


class MissingMetadata(ValueError):
    pass


def _local(tag):
    return re.sub(r"^\{.*\}", "", tag).lower()


def _find_float(root, keys):
    for el in root.iter():
        if _local(el.tag) in keys and el.text:
            m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", el.text)
            if m:
                return float(m.group())
    return None


def _find_text(root, keys):
    for el in root.iter():
        if _local(el.tag) in keys and el.text and el.text.strip():
            return el.text.strip()
    return None


def _norm_sensor(s):
    s = (s or "").upper().replace("-", "").replace(" ", "")
    for name in ["OHRC", "TMC2", "IIRS", "DFSAR", "NAC", "WAC", "SELENE"]:
        if name in s:
            return name
    return s or "UNKNOWN"


def parse_pds4_label(path, **overrides) -> ImageMeta:
    """Parse a PDS4 .xml label. Any field can be forced via keyword overrides
    (sensor=, gsd=, sun_el=, sun_az=)."""
    root = ET.parse(path).getroot()
    sun_el = overrides.get("sun_el", _find_float(root, SUN_EL_KEYS))
    if sun_el is None:
        inc = _find_float(root, INC_KEYS)
        sun_el = None if inc is None else 90.0 - inc
    sun_az = overrides.get("sun_az", _find_float(root, SUN_AZ_KEYS))
    gsd = overrides.get("gsd", _find_float(root, GSD_KEYS))
    sensor = overrides.get("sensor", _norm_sensor(_find_text(root, SENSOR_KEYS)))
    missing = [n for n, v in [("sun_el", sun_el), ("sun_az", sun_az), ("gsd", gsd)] if v is None]
    if missing:
        raise MissingMetadata(
            f"{path}: could not find {missing}. Edit the *_KEYS lists in metadata.py "
            f"to match your label's element names, or pass them as overrides.")
    return ImageMeta(sensor=sensor, gsd=float(gsd), sun_el=float(sun_el), sun_az=float(sun_az))


def load_meta_json(path) -> ImageMeta:
    d = json.load(open(path))
    return ImageMeta(sensor=_norm_sensor(d["sensor"]), gsd=d["gsd"],
                     sun_el=d["sun_el"], sun_az=d["sun_az"])
