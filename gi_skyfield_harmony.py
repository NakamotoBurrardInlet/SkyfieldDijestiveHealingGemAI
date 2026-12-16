import asyncio
import json
import math
import os
import socket
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import mne
import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from scipy import signal
from skyfield.api import EarthSatellite, load, wgs84


BASE_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path(".").resolve()
)
LOG_PATH = BASE_DIR / "gi_skyfield_telemetry.log"
DB_PATH = BASE_DIR / "gi_skyfield_telemetry.db"
MCCOS_PATH = BASE_DIR / "gi_skyfield_telemetry.mccos"
VECTOR_TOKEN_TAG = "->sdd%11021eMm--> * 41emC(45+69B)"

# Observer reference coordinates (Vancouver, BC)
OBSERVER_LAT = 49.2827
OBSERVER_LON = -123.1207
OBSERVER_ELEV_M = 30.0


@dataclass(frozen=True)
class SymmetricalMappingNode:
    node_id: str
    region: str
    bilateral_axis: str
    axial_position_cm: float
    intrinsic_cpm: float
    phase_offset_rad: float
    amplitude_scale: float
    baseline_mucosal_perfusion: float
    icc_coupling_weight: float


SYMMETRICAL_NODES: tuple[SymmetricalMappingNode, ...] = (
    SymmetricalMappingNode("N01", "proximal_corpus_GC", "greater_curvature", 4.0, 3.04, 0.00, 1.02, 0.93, 0.96),
    SymmetricalMappingNode("N02", "proximal_corpus_LC", "lesser_curvature",  4.0, 3.02, 0.02, 1.00, 0.92, 0.95),
    SymmetricalMappingNode("N03", "mid_corpus_GC",      "greater_curvature", 8.0, 3.01, 0.42, 1.10, 0.90, 0.94),
    SymmetricalMappingNode("N04", "mid_corpus_LC",      "lesser_curvature",  8.0, 3.00, 0.44, 1.08, 0.89, 0.94),
    SymmetricalMappingNode("N05", "distal_corpus_GC",   "greater_curvature", 12.0, 2.99, 0.88, 1.16, 0.87, 0.92),
    SymmetricalMappingNode("N06", "distal_corpus_LC",   "lesser_curvature",  12.0, 2.98, 0.90, 1.14, 0.86, 0.91),
    SymmetricalMappingNode("N07", "antrum_oral_GC",     "greater_curvature", 16.0, 2.97, 1.35, 1.24, 0.85, 0.89),
    SymmetricalMappingNode("N08", "antrum_oral_LC",     "lesser_curvature",  16.0, 2.96, 1.37, 1.20, 0.84, 0.88),
    SymmetricalMappingNode("N09", "antrum_terminal_GC", "greater_curvature", 20.0, 2.95, 1.82, 1.20, 0.82, 0.86),
    SymmetricalMappingNode("N10", "antrum_terminal_LC", "lesser_curvature",  20.0, 2.94, 1.84, 1.16, 0.81, 0.85),
    SymmetricalMappingNode("N11", "pyloric_sphincter",  "axial_ref",         23.0, 3.00, 2.15, 0.95, 0.88, 0.93),
    SymmetricalMappingNode("N12", "duodenal_bulb_ref",  "axial_ref",         26.0, 11.40, 2.45, 0.75, 0.94, 0.96),
)


@dataclass(frozen=True)
class PopulationCohortProfile:
    cohort_id: str
    phenotype: str
    population_weight: float
    baseline_dysrhythmia_cpm: float
    vagal_tone_factor: float
    entrainment_gain_k: float


GLOBAL_COHORTS: tuple[PopulationCohortProfile, ...] = (
    PopulationCohortProfile("C_NORM", "Normogastric_Baseline",      0.40, 3.00, 0.95, 1.40),
    PopulationCohortProfile("C_BRAD", "Bradygastric_Hypomotility",  0.25, 2.05, 0.72, 1.85),
    PopulationCohortProfile("C_TACH", "Tachygastric_Stress_State",  0.20, 4.15, 0.68, 1.95),
    PopulationCohortProfile("C_MUC",  "Mucosal_Repair_Recovery",    0.15, 2.75, 0.82, 1.75),
)


# Representative Two-Line Element (TLE) sets for SGP4 pass simulation across orbital shells
SAMPLE_CONSTELLATION_TLES: dict[str, tuple[str, str, str]] = {
    "STARLINK-SHELL-A": (
        "STARLINK-1008",
        "1 44714U 19074B   26349.50000000  .00001234  00000-0  10234-3 0  9991",
        "2 44714  53.0540 120.4512 0001450  88.1234 271.9876 15.06391234389120",
    ),
    "LEO-COMMS-SHELL-B": (
        "ONEWEB-0012",
        "1 44057U 19010A   26349.50000000  .00000112  00000-0  45123-4 0  9994",
        "2 44057  87.8912  45.1234 0001890  92.4567 267.6543 13.10456789361205",
    ),
    "LEO-COMMS-SHELL-C": (
        "IRIDIUM-106",
        "1 41917U 17003A   26349.50000000  .00000185  00000-0  61234-4 0  9998",
        "2 41917  86.3945 210.7890 0002100  85.1122 275.0011 14.34219876412345",
    ),
}


class GlobalDigestiveHarmonyAssessment(BaseModel):
    """Structured clinical-research interpretation schema for Gemini AI."""

    global_normogastric_index: float = Field(
        description="0.0 to 100.0 composite score of multi-cohort 3.0 cpm slow-wave entrainment."
    )
    bilateral_symmetry_status: str = Field(
        description="Evaluation of greater vs. lesser curvature phase coherence and amplitude symmetry."
    )
    kuramoto_synchronization_summary: str = Field(
        description="Analysis of ICC phase-locking order parameter R(t) and dysrhythmia suppression."
    )
    mucosal_cytoprotection_outlook: str = Field(
        description="Assessment of microcirculatory perfusion, epithelial restitution, and vagal tone."
    )
    recommended_pacing_parameters: str = Field(
        description="Suggested bioelectronic pulse frequency (cpm), phase gradient, and duty cycle."
    )


class SkyfieldOrbitalTracker:
    """
    Computes real-time planetary ephemerides (de421.bsp) and topocentric SGP4 satellite
    geometry relative to a ground receiver station.
    """

    def __init__(self, lat: float = OBSERVER_LAT, lon: float = OBSERVER_LON, elev_m: float = OBSERVER_ELEV_M):
        self.ts = load.timescale()
        self.ephemeris = load("de421.bsp")
        self.earth = self.ephemeris["earth"]
        self.sun = self.ephemeris["sun"]
        self.moon = self.ephemeris["moon"]
        self.ground_station = wgs84.latlon(lat, lon, elevation_m=elev_m)
        self.observer = self.earth + self.ground_station

        self.satellites: dict[str, EarthSatellite] = {}
        for shell_name, (sat_name, l1, l2) in SAMPLE_CONSTELLATION_TLES.items():
            self.satellites[shell_name] = EarthSatellite(l1, l2, sat_name, self.ts)

    def sample_ephemeris_and_passes(self) -> dict:
        t = self.ts.now()

        # Solar and lunar topocentric angles (circadian / gravitational reference)
        sun_alt, sun_az, sun_dist = self.observer.at(t).observe(self.sun).apparent().altaz()
        moon_alt, moon_az, moon_dist = self.observer.at(t).observe(self.moon).apparent().altaz()

        passes = []
        for shell_name, sat in self.satellites.items():
            diff = sat - self.ground_station
            topocentric = diff.at(t)
            alt, az, distance = topocentric.altaz()
            geocentric = sat.at(t)
            subpoint = wgs84.geographic_position_of(geocentric)

            passes.append(
                {
                    "shell": shell_name,
                    "satellite": sat.name,
                    "sub_lat_deg": round(float(subpoint.latitude.degrees), 4),
                    "sub_lon_deg": round(float(subpoint.longitude.degrees), 4),
                    "altitude_km": round(float(subpoint.elevation.km), 2),
                    "elevation_deg": round(float(alt.degrees), 2),
                    "azimuth_deg": round(float(az.degrees), 2),
                    "slant_range_km": round(float(distance.km), 2),
                    "in_line_of_sight": bool(alt.degrees > 0.0),
                }
            )

        return {
            "ephemeris_file": "de421.bsp",
            "utc_jd": round(float(t.ut1), 6),
            "sun_elevation_deg": round(float(sun_alt.degrees), 2),
            "moon_elevation_deg": round(float(moon_alt.degrees), 2),
            "moon_distance_km": round(float(moon_dist.km), 1),
            "tracked_shells": passes,
        }


def classify_gastric_band(dominant_hz: float) -> str:
    cpm = dominant_hz * 60.0
    if cpm < 2.4:
        return "bradygastria_band"
    if cpm <= 3.6:
        return "normogastria_band"
    return "tachygastria_band"


def solve_kuramoto_entrainment(
    natural_freqs_rad_s: np.ndarray,
    initial_phases: np.ndarray,
    coupling_k: float,
    target_freq_rad_s: float,
    t_vec: np.ndarray,
) -> tuple[np.ndarray, float]:
    n_nodes = len(natural_freqs_rad_s)
    n_samples = len(t_vec)
    dt = float(t_vec[1] - t_vec[0]) if n_samples > 1 else 0.1

    phases = np.zeros((n_nodes, n_samples), dtype=np.float64)
    phases[:, 0] = initial_phases

    for idx in range(1, n_samples):
        theta = phases[:, idx - 1]
        target_phase = target_freq_rad_s * t_vec[idx - 1]
        sin_diff = np.sin(theta[:, None] - theta[None, :])
        icc_interaction = -(coupling_k / n_nodes) * np.sum(sin_diff, axis=1)
        pacemaker_pull = -0.65 * coupling_k * np.sin(theta - target_phase)
        dtheta_dt = natural_freqs_rad_s + icc_interaction + pacemaker_pull
        phases[:, idx] = theta + dtheta_dt * dt

    order_r = float(np.abs(np.mean(np.exp(1j * phases[:, -1]))))
    return phases, round(order_r, 4)


def compute_bilateral_symmetry_index(node_rows: list[dict]) -> float:
    gc_nodes = [r for r in node_rows if r["bilateral_axis"] == "greater_curvature"]
    lc_nodes = [r for r in node_rows if r["bilateral_axis"] == "lesser_curvature"]
    if len(gc_nodes) != len(lc_nodes) or not gc_nodes:
        return 0.0

    asymmetries = []
    for gc, lc in zip(gc_nodes, lc_nodes):
        amp_asym = abs(gc["inst_amp"] - lc["inst_amp"]) / max(gc["inst_amp"] + lc["inst_amp"], 1e-6)
        cpm_asym = abs(gc["peak_cpm"] - lc["peak_cpm"]) / max(gc["peak_cpm"] + lc["peak_cpm"], 1e-6)
        asymmetries.append(0.5 * (amp_asym + cpm_asym))

    return round(max(0.0, min(1.0, 1.0 - float(np.mean(asymmetries)))), 4)


def compute_aboral_propagation_velocity(
    nodes: tuple[SymmetricalMappingNode, ...],
    inst_phases_rad: list[float],
    dominant_hz: float,
) -> float:
    gc_indices = [i for i, n in enumerate(nodes) if n.bilateral_axis == "greater_curvature"]
    gc_phases = np.unwrap([inst_phases_rad[i] for i in gc_indices])
    gc_positions = [nodes[i].axial_position_cm for i in gc_indices]

    phase_diffs = np.diff(gc_phases)
    dist_diffs = np.diff(gc_positions)
    mean_phase_grad = float(np.mean(np.abs(phase_diffs) / np.maximum(dist_diffs, 1e-3)))

    if mean_phase_grad < 1e-6 or dominant_hz <= 0:
        return 0.0
    return round(float((2.0 * np.pi * dominant_hz) / mean_phase_grad), 3)


def compute_global_harmonized_telemetry(
    elapsed_sec: float,
    orbital_snapshot: dict,
    nodes: tuple[SymmetricalMappingNode, ...] = SYMMETRICAL_NODES,
    cohorts: tuple[PopulationCohortProfile, ...] = GLOBAL_COHORTS,
    sfreq: float = 10.0,
    window_sec: float = 30.0,
) -> dict:
    n_samples = max(int(window_sec * sfreq), 128)
    t_vec = elapsed_sec + (np.arange(n_samples, dtype=np.float64) / sfreq)
    target_hz = 0.05  # 3.0 cpm normogastric rhythm
    target_omega = 2.0 * np.pi * target_hz

    gastric_nodes = nodes[:11]
    natural_omegas = np.array(
        [2.0 * np.pi * (n.intrinsic_cpm / 60.0) for n in gastric_nodes], dtype=np.float64
    )
    init_phases = np.array(
        [n.phase_offset_rad + (2.0 * np.pi * target_hz * elapsed_sec) for n in gastric_nodes],
        dtype=np.float64,
    )

    phase_trajectories, kuramoto_order_r = solve_kuramoto_entrainment(
        natural_freqs_rad_s=natural_omegas,
        initial_phases=init_phases,
        coupling_k=1.35,
        target_freq_rad_s=target_omega,
        t_vec=t_vec,
    )

    node_rows = []
    channels = []
    ch_names = []
    raw_phases_rad = []

    for idx, nd in enumerate(nodes):
        vagal_resp_mod = 0.035 * np.sin(2.0 * np.pi * 0.25 * t_vec)

        if idx < len(gastric_nodes):
            slow_wave = nd.amplitude_scale * nd.icc_coupling_weight * np.sin(phase_trajectories[idx])
            duodenal_crosstalk = 0.14 * np.sin(
                2.0 * np.pi * (11.4 / 60.0) * t_vec + (0.5 * nd.phase_offset_rad)
            )
            composite = slow_wave + duodenal_crosstalk + vagal_resp_mod
        else:
            composite = (
                nd.amplitude_scale
                * np.sin(2.0 * np.pi * (nd.intrinsic_cpm / 60.0) * t_vec + nd.phase_offset_rad)
                + vagal_resp_mod
            )

        sos = signal.butter(2, [0.02, 0.50], btype="bandpass", fs=sfreq, output="sos")
        filtered = signal.sosfiltfilt(sos, composite)

        analytic = signal.hilbert(filtered)
        inst_amp = float(np.abs(analytic)[-1])
        inst_phase_rad = float(np.angle(analytic)[-1])
        raw_phases_rad.append(inst_phase_rad)

        freqs, psd = signal.welch(filtered, fs=sfreq, nperseg=min(n_samples, 256))
        gastric_mask = (freqs >= 0.015) & (freqs <= 0.15)
        if np.any(gastric_mask):
            sub_freqs = freqs[gastric_mask]
            sub_psd = psd[gastric_mask]
            peak_hz = float(sub_freqs[int(np.argmax(sub_psd))])
            band_power = float(np.trapezoid(sub_psd, sub_freqs))
        else:
            peak_hz = float(freqs[int(np.argmax(psd))])
            band_power = float(np.max(psd))

        perfusion_idx = round(
            min(
                1.0,
                nd.baseline_mucosal_perfusion
                * (0.92 + 0.06 * kuramoto_order_r + 0.05 * np.tanh(band_power * 4.0)),
            ),
            4,
        )
        epithelial_restitution_rate = round(
            perfusion_idx * nd.icc_coupling_weight * (1.35 + 0.20 * kuramoto_order_r), 3
        )

        channels.append(filtered)
        ch_names.append(nd.node_id)

        node_rows.append(
            {
                "node_id": nd.node_id,
                "region": nd.region,
                "bilateral_axis": nd.bilateral_axis,
                "axial_cm": nd.axial_position_cm,
                "sample_mv_sim": round(float(filtered[-1]), 4),
                "inst_amp": round(inst_amp, 4),
                "inst_phase_deg": round(float(np.degrees(inst_phase_rad)), 2),
                "peak_hz": round(peak_hz, 4),
                "peak_cpm": round(peak_hz * 60.0, 2),
                "band_power": round(band_power, 6),
                "band_class": classify_gastric_band(peak_hz),
                "mucosal_perfusion_idx": perfusion_idx,
                "epithelial_restitution_um_min": epithelial_restitution_rate,
            }
        )

    raw = mne.io.RawArray(
        np.vstack(channels),
        info=mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types=["misc"] * len(ch_names)),
        verbose=False,
    )
    mne_last = raw.get_data()[:, -1]

    cohort_summaries = []
    weighted_harmonized_cpm = 0.0
    weighted_healing_gain = 0.0

    for ch in cohorts:
        relaxation = math.exp(-0.18 * ch.entrainment_gain_k * min(elapsed_sec, 30.0))
        current_cpm = 3.0 + (ch.baseline_dysrhythmia_cpm - 3.0) * relaxation
        freq_error = abs(current_cpm - 3.0)
        healing_efficiency = round(
            max(0.0, min(100.0, (1.0 - (freq_error / 2.0)) * ch.vagal_tone_factor * 100.0)), 2
        )
        weighted_harmonized_cpm += ch.population_weight * current_cpm
        weighted_healing_gain += ch.population_weight * healing_efficiency

        cohort_summaries.append(
            {
                "cohort_id": ch.cohort_id,
                "phenotype": ch.phenotype,
                "population_weight": ch.population_weight,
                "baseline_cpm": ch.baseline_dysrhythmia_cpm,
                "harmonized_cpm": round(current_cpm, 3),
                "healing_efficiency_pct": healing_efficiency,
            }
        )

    gastric_rows = node_rows[:11]
    mean_gastric_cpm = round(float(np.mean([r["peak_cpm"] for r in gastric_rows])), 2)
    mean_power = round(float(np.mean([r["band_power"] for r in gastric_rows])), 6)
    mean_perfusion = round(float(np.mean([r["mucosal_perfusion_idx"] for r in gastric_rows])), 4)
    mean_restitution = round(
        float(np.mean([r["epithelial_restitution_um_min"] for r in gastric_rows])), 3
    )
    bilateral_symmetry = compute_bilateral_symmetry_index(node_rows)
    propagation_velocity_cms = compute_aboral_propagation_velocity(
        nodes, raw_phases_rad, dominant_hz=mean_gastric_cpm / 60.0
    )

    return {
        "vector_tag": VECTOR_TOKEN_TAG,
        "target_universal_cpm": 3.00,
        "mean_gastric_cpm": mean_gastric_cpm,
        "global_cohort_harmonized_cpm": round(weighted_harmonized_cpm, 3),
        "global_digestive_healing_index": round(weighted_healing_gain, 2),
        "kuramoto_order_parameter_r": kuramoto_order_r,
        "bilateral_symmetry_index": bilateral_symmetry,
        "aboral_propagation_velocity_cms": propagation_velocity_cms,
        "mean_band_power": mean_power,
        "mean_mucosal_perfusion_idx": mean_perfusion,
        "mean_epithelial_restitution_um_min": mean_restitution,
        "mne_channel_count": len(ch_names),
        "mne_last_sample_mean": round(float(np.mean(mne_last)), 4),
        "skyfield_orbital_context": orbital_snapshot,
        "cohorts": cohort_summaries,
        "nodes": node_rows,
    }


async def analyze_with_gemini_ai(
    client: genai.Client | None,
    telemetry: dict,
    model_name: str = "gemini-2.5-flash",
) -> dict:
    if client is None:
        return {
            "status": "skipped_no_api_key",
            "note": "Set GEMINI_API_KEY in environment to enable live google-genai analysis.",
        }

    prompt = (
        "Evaluate this 12-node bilaterally symmetrical gastric electrophysiology and multi-cohort "
        "frequency harmonization telemetry frame alongside Skyfield orbital/ephemeris context.\n\n"
        f"TELEMETRY_JSON:\n{json.dumps(telemetry, indent=2)}"
    )

    try:
        response = await client.aio.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "You are a computational gastroenterology and bioelectronic medicine AI engine. "
                    "Provide structured physiological assessments grounded in coupled oscillator "
                    "slow-wave dynamics, bilateral gastric mapping, and vagal-mucosal cytoprotection."
                ),
                response_mime_type="application/json",
                response_schema=GlobalDigestiveHarmonyAssessment,
                temperature=0.2,
            ),
        )
        return {"status": "ok", "model": model_name, "assessment": json.loads(response.text)}
    except Exception as exc:
        return {"status": "error", "error": str(exc)}


def init_sqlite(db_path: Path = DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS telemetry_frames (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp_utc TEXT NOT NULL,
            elapsed_sec REAL NOT NULL,
            vector_tag TEXT NOT NULL,
            mean_gastric_cpm REAL NOT NULL,
            global_cohort_cpm REAL NOT NULL,
            global_healing_index REAL NOT NULL,
            kuramoto_order_r REAL NOT NULL,
            bilateral_symmetry REAL NOT NULL,
            propagation_velocity_cms REAL NOT NULL,
            mean_mucosal_perfusion_idx REAL NOT NULL,
            ai_status TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def persist_outputs(
    record: dict,
    conn: sqlite3.Connection,
    log_path: Path = LOG_PATH,
    mccos_path: Path = MCCOS_PATH,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mccos_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(json.dumps(record) + "\n")

    t = record["telemetry"]
    ai_status = record.get("gemini_ai_analysis", {}).get("status", "none")

    conn.execute(
        """
        INSERT INTO telemetry_frames (
            timestamp_utc, elapsed_sec, vector_tag, mean_gastric_cpm,
            global_cohort_cpm, global_healing_index, kuramoto_order_r,
            bilateral_symmetry, propagation_velocity_cms,
            mean_mucosal_perfusion_idx, ai_status, payload_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record["timestamp_utc"],
            record["elapsed_sec"],
            t["vector_tag"],
            t["mean_gastric_cpm"],
            t["global_cohort_harmonized_cpm"],
            t["global_digestive_healing_index"],
            t["kuramoto_order_parameter_r"],
            t["bilateral_symmetry_index"],
            t["aboral_propagation_velocity_cms"],
            t["mean_mucosal_perfusion_idx"],
            ai_status,
            json.dumps(record),
        ),
    )
    conn.commit()

    mccos_bundle = {
        "format": "mccos_gi_skyfield_harmony_v4_genai",
        "updated_utc": record["timestamp_utc"],
        "latest_frame": record,
    }
    mccos_path.write_text(json.dumps(mccos_bundle, indent=2), encoding="utf-8")


async def run_terminal_loop(
    interval_sec: float = 1.0,
    ai_every_n_cycles: int = 5,
    max_cycles: int | None = None,
) -> None:
    """
    Stream Skyfield orbital pass metrics + symmetrical GI harmony telemetry to terminal,
    local loopback UDP socket (127.0.0.1), Gemini AI, and .log/.db/.mccos archives.
    """
    conn = init_sqlite(DB_PATH)
    tracker = SkyfieldOrbitalTracker()
    start_mono = time.monotonic()
    cycle = 0

    # Local loopback-only UDP socket with OS-assigned ephemeral port (port 0)
    local_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    local_sock.bind(("127.0.0.1", 0))
    bound_host, bound_port = local_sock.getsockname()

    api_key = os.environ.get("GEMINI_API_KEY")
    ai_client = genai.Client(api_key=api_key) if api_key else None
    latest_ai_result: dict = {
        "status": "pending" if ai_client else "skipped_no_api_key"
    }

    print(
        f"Starting Skyfield + GI Harmony Telemetry | token={VECTOR_TOKEN_TAG} | "
        f"local_udp={bound_host}:{bound_port} (loopback-only) | "
        f"google-genai={'ENABLED' if ai_client else 'DISABLED'}"
    )

    try:
        while max_cycles is None or cycle < max_cycles:
            cycle += 1
            now_utc = datetime.now(timezone.utc)
            elapsed = time.monotonic() - start_mono

            orbital_snapshot = tracker.sample_ephemeris_and_passes()
            telemetry = compute_global_harmonized_telemetry(
                elapsed_sec=elapsed, orbital_snapshot=orbital_snapshot
            )

            if ai_client and (cycle == 1 or cycle % ai_every_n_cycles == 0):
                latest_ai_result = await analyze_with_gemini_ai(ai_client, telemetry)

            record = {
                "cycle": cycle,
                "timestamp_utc": now_utc.isoformat(),
                "elapsed_sec": round(elapsed, 3),
                "local_loopback_endpoint": f"{bound_host}:{bound_port}",
                "telemetry": telemetry,
                "gemini_ai_analysis": latest_ai_result,
            }
            persist_outputs(record, conn=conn)

            # Publish compact telemetry frame to local loopback socket
            summary_packet = json.dumps(
                {
                    "cycle": cycle,
                    "gastric_cpm": telemetry["mean_gastric_cpm"],
                    "kuramoto_r": telemetry["kuramoto_order_parameter_r"],
                    "symmetry": telemetry["bilateral_symmetry_index"],
                    "healing_idx": telemetry["global_digestive_healing_index"],
                    "visible_sats": sum(
                        1 for s in orbital_snapshot["tracked_shells"] if s["in_line_of_sight"]
                    ),
                }
            ).encode("utf-8")
            local_sock.sendto(summary_packet, (bound_host, bound_port))

            sat_str = " | ".join(
                f"{s['shell']}:el={s['elevation_deg']:+.1f}deg"
                for s in orbital_snapshot["tracked_shells"]
            )
            print(
                f"[{cycle:04d}] {record['timestamp_utc']} | "
                f"gastric={telemetry['mean_gastric_cpm']:.2f}cpm | "
                f"R={telemetry['kuramoto_order_parameter_r']:.3f} | "
                f"sym={telemetry['bilateral_symmetry_index']:.3f} | "
                f"idx={telemetry['global_digestive_healing_index']:.1f}% | {sat_str}"
            )

            if latest_ai_result.get("status") == "ok" and (
                cycle == 1 or cycle % ai_every_n_cycles == 0
            ):
                assess = latest_ai_result["assessment"]
                print(
                    f"   ↳ [Gemini AI] HarmonyIdx={assess['global_normogastric_index']:.1f}/100 | "
                    f"Symmetry: {assess['bilateral_symmetry_status']}"
                )

            await asyncio.sleep(interval_sec)
    finally:
        local_sock.close()
        conn.close()


if __name__ == "__main__":
    try:
        asyncio.run(run_terminal_loop())
    except KeyboardInterrupt:
        print("\nStopped Skyfield + GI Harmony Telemetry.")
