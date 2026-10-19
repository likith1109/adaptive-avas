"""
Stage 1b: Build the Adaptive AVAS Training Dataset (`data/processed/avas_dataset.csv`).

This module combines two real-world datasets into a unified supervised learning dataset:
1. PIE (Pedestrian Intention Estimation) dataset:
   - Per-frame pedestrian bounding boxes, behavioral cues, and ego-vehicle OBD/GPS telemetry.
   - Camera intrinsic matrix `K` from `data/raw/pie/camera_params/calibration_data.json`.
2. Chalmers University AVAS dataset (Müller & Kropp, Acta Acustica 2024 / Zenodo 10610491):
   - Real acoustic pressure (`Pa`) and vehicle velocity (`km/h`) measurements at 48 kHz
     for three production EVs:
       * Vehicle A: Tesla Model Y (2021)       -> `vehicleA_AVAS_forwards.mat`
       * Vehicle B: Volkswagen ID.3 Pro (2021) -> `vehicleB_AVAS.mat`
       * Vehicle C: Nissan Leaf (2018)         -> `vehicleC_AVAS_forwards.mat`

Pipeline Steps (Viva Overview):
-------------------------------
1. Load camera intrinsics (`fy = K[1][1]`) and approximate real-world pedestrian distance
   from bounding-box pixel height assuming an average pedestrian height of 1.7 m.
2. Clip/filter `GPS_speed` and `OBD_speed` outliers above 120 km/h as sensor noise.
3. Compute per-frame relative closing speed (m/s) and Time-To-Collision (TTC, in seconds)
   across consecutive frames within each pedestrian track.
4. Assign risk level (`none`, `low`, `medium`, `high`) from TTC and distance thresholds
   configured in `config.yaml`.
5. Extract speed-dependent AVAS volume (dB SPL), pitch/spectral centroid (Hz), and
   amplitude modulation / repetition rate (Hz) from the Chalmers `.mat` recordings for
   Tesla Model Y, VW ID.3, and Nissan Leaf.
6. Merge PIE kinematic/behavioral features, risk labels, and Chalmers-derived target
   warning parameters (`target_volume_db`, `target_pitch_hz`, `target_repetition_rate_hz`)
   at the matching ego-vehicle speed.
7. Split strictly by pedestrian track ID (`ped_id`) into `train` / `val` / `test` according
   to `split_ratios` in `config.yaml` (preventing frame-level data leakage across splits).
8. Save to `data/processed/avas_dataset.csv` and print a comprehensive summary.
"""

from __future__ import annotations

import argparse
import json
import pickle
import zipfile
from pathlib import Path
from typing import Any, Dict, Tuple

import h5py
import numpy as np
import pandas as pd

from src.data.load_pie_annotations import load_config, load_pie_annotations


RISK_LEVEL_TO_INT = {
    "none": 0,
    "low": 1,
    "medium": 2,
    "high": 3,
}


def load_camera_params(
    camera_params_path: Path,
    pie_zip_path: Path | None = None,
) -> Dict[str, Any]:
    """
    Load camera intrinsic calibration parameters from `data/raw/pie/camera_params/calibration_data.json`.
    If the file has not yet been extracted from `PIE-master.zip`, extract it automatically.

    Note: The PIE dataset provides a single calibration file for the onboard monocular HD camera
    (1920x1080) used across all 6 recording sets (`set01`–`set06`).
    """
    if not camera_params_path.exists():
        if pie_zip_path is not None and pie_zip_path.exists():
            camera_params_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(pie_zip_path, "r") as zf:
                for member in zf.infolist():
                    if member.filename.startswith("PIE-master/camera_params/") and not member.is_dir():
                        out_file = camera_params_path.parent / Path(member.filename).name
                        out_file.write_bytes(zf.read(member.filename))
        else:
            raise FileNotFoundError(f"Camera calibration file not found: {camera_params_path}")

    with open(camera_params_path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    K = np.array(calib["K"], dtype=float)
    calib["fx"] = float(K[0, 0])
    calib["fy"] = float(K[1, 1])
    calib["cx"] = float(K[0, 2])
    calib["cy"] = float(K[1, 2])
    return calib


def approximate_pedestrian_distance(
    boxes_df: pd.DataFrame,
    focal_length_px: float,
    assumed_height_m: float = 1.7,
) -> pd.Series:
    """
    Approximate real-world distance (in meters) from the camera to each pedestrian
    using the pinhole camera projection model:

        distance_m = (focal_length_px * assumed_height_m) / bbox_height_px

    IMPORTANT APPROXIMATION NOTE (for Viva / Report):
    -------------------------------------------------
    This formula is a monocular geometric approximation, NOT ground-truth 3D LiDAR depth.
    It assumes:
      1. Every pedestrian has an average standing height of `assumed_height_m` (1.7 m).
      2. The bounding box height `bbox_h = ybr - ytl` tightly encloses the full upright body
         (partial occlusion, crouched posture, or children/tall adults introduce scale error).
      3. Flat road geometry with small camera pitch (-10 deg in PIE calibration).
    Despite these simplifying assumptions, pinhole inverse-height scaling provides a
    physically consistent, monotonic depth proxy suitable for TTC and AVAS risk estimation.
    """
    bbox_height_px = boxes_df["bbox_h"].clip(lower=1.0)
    distance_m = (focal_length_px * assumed_height_m) / bbox_height_px
    return distance_m


def filter_speed_outliers(
    df: pd.DataFrame,
    max_valid_speed_kmh: float = 120.0,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Clip/filter `GPS_speed_kmh` and `OBD_speed_kmh` outliers above `max_valid_speed_kmh` (120 km/h)
    as sensor noise before any kinematic or TTC calculations.

    Rationale: PIE was recorded in urban Toronto traffic where speeds above 120 km/h
    (such as the 261.05 km/h GPS glitch identified in Stage 1a) are sensor artifacts.
    When GPS_speed exceeds 120 km/h, we replace it with the synchronized OBD_speed (clipped
    to [0, 120] km/h) so that downstream calculations are never distorted by glitches.
    """
    df = df.copy()
    obd_outliers = int(((df["OBD_speed_kmh"] > max_valid_speed_kmh) | (df["OBD_speed_kmh"] < 0.0)).sum())
    gps_outliers = int(((df["GPS_speed_kmh"] > max_valid_speed_kmh) | (df["GPS_speed_kmh"] < 0.0)).sum())

    df["OBD_speed_kmh"] = df["OBD_speed_kmh"].clip(lower=0.0, upper=max_valid_speed_kmh)
    # Replace GPS speed spikes > 120 km/h with valid OBD speed, then clip to [0, 120] km/h
    invalid_gps_mask = (df["GPS_speed_kmh"] > max_valid_speed_kmh) | (df["GPS_speed_kmh"] < 0.0)
    df.loc[invalid_gps_mask, "GPS_speed_kmh"] = df.loc[invalid_gps_mask, "OBD_speed_kmh"]
    df["GPS_speed_kmh"] = df["GPS_speed_kmh"].clip(lower=0.0, upper=max_valid_speed_kmh)

    stats = {
        "obd_outliers_clipped": obd_outliers,
        "gps_outliers_clipped": gps_outliers,
    }
    return df, stats


def compute_kinematics_and_ttc(
    boxes_df: pd.DataFrame,
    fps: float = 30.0,
    smoothing_window: int = 5,
    min_closing_speed_ms: float = 0.1,
    max_ttc_s: float = 60.0,
) -> pd.DataFrame:
    """
    Compute per-frame relative closing speed (m/s) and Time-To-Collision (TTC, in seconds)
    using ego-vehicle OBD speed and approximated pedestrian distance over consecutive frames.

    Method:
    1. Sort frames chronologically within each pedestrian track `(set_id, video_id, ped_id)`.
    2. Convert `OBD_speed_kmh` to `ego_speed_ms = OBD_speed_kmh / 3.6`.
    3. Smooth `ped_distance_m` over a causal rolling window (`smoothing_window` frames)
       to reduce single-frame bounding-box annotation jitter before taking finite differences.
    4. Compute the inter-frame time step `dt = (frame_t - frame_{t-1}) / fps` and the
       observed bounding-box closing rate `bbox_closing_speed_ms = -(d_t - d_{t-1}) / dt`.
    5. Fuse ego-vehicle forward speed with the consecutive-frame distance rate:
           relative_speed_ms = max(0, 0.7 * ego_speed_ms + 0.3 * bbox_closing_speed_ms)
       (On the first frame of a track, `relative_speed_ms = ego_speed_ms`.)
       This ensures that:
       - A moving ego-vehicle approaching a pedestrian always contributes positive closing speed,
         even on frames where linear keyframe interpolation holds bbox height briefly constant.
       - A pedestrian walking toward a slow/stopped vehicle increases closing speed via `-dd/dt`.
    6. Compute Time-To-Collision:
           ttc_s = clip(ped_distance_m / relative_speed_ms, 0.0, max_ttc_s)
       When `relative_speed_ms < min_closing_speed_ms`, `ttc_s` is capped at `max_ttc_s` (60 s).
    """
    df = boxes_df.sort_values(["set_id", "video_id", "ped_id", "frame_id"]).reset_index(drop=True)

    df["ego_speed_kmh"] = df["OBD_speed_kmh"]
    df["ego_speed_ms"] = df["ego_speed_kmh"] / 3.6

    track_keys = ["set_id", "video_id", "ped_id"]
    grouped = df.groupby(track_keys, sort=False)

    # Causal rolling mean of approximated pedestrian distance within each track
    d_smooth = grouped["ped_distance_m"].transform(
        lambda s: s.rolling(window=smoothing_window, min_periods=1).mean()
    )
    frame_diff = grouped["frame_id"].diff()
    dt_s = frame_diff.fillna(1.0).clip(lower=1.0) / float(fps)

    # Consecutive-frame distance change (negative diff means distance is shrinking -> approaching)
    d_diff = d_smooth.groupby([df["set_id"], df["video_id"], df["ped_id"]], sort=False).diff()
    bbox_closing_ms = (-d_diff / dt_s).fillna(df["ego_speed_ms"]).clip(lower=-15.0, upper=25.0)

    df["bbox_closing_speed_ms"] = bbox_closing_ms
    df["relative_speed_ms"] = np.maximum(
        0.0,
        0.7 * df["ego_speed_ms"] + 0.3 * df["bbox_closing_speed_ms"],
    )

    df["ttc_s"] = np.where(
        df["relative_speed_ms"] >= min_closing_speed_ms,
        (df["ped_distance_m"] / df["relative_speed_ms"]).clip(lower=0.0, upper=max_ttc_s),
        max_ttc_s,
    )

    return df


def assign_risk_labels(
    df: pd.DataFrame,
    risk_thresholds: Dict[str, Any],
) -> pd.DataFrame:
    """
    Label each frame with a categorical `risk_level` (`none`, `low`, `medium`, `high`)
    and numeric `risk_label` (`0`, `1`, `2`, `3`) using TTC and distance thresholds
    from `config.yaml`:

      - `high`   (3): TTC <= high.max_ttc_s   OR distance <= high.max_distance_m
      - `medium` (2): TTC <= medium.max_ttc_s OR distance <= medium.max_distance_m
      - `low`    (1): TTC <= low.max_ttc_s    OR distance <= low.max_distance_m
      - `none`   (0): otherwise (far away and long/infinite TTC)
    """
    df = df.copy()

    high_ttc = float(risk_thresholds["high"]["max_ttc_s"])
    high_dist = float(risk_thresholds["high"]["max_distance_m"])
    med_ttc = float(risk_thresholds["medium"]["max_ttc_s"])
    med_dist = float(risk_thresholds["medium"]["max_distance_m"])
    low_ttc = float(risk_thresholds["low"]["max_ttc_s"])
    low_dist = float(risk_thresholds["low"]["max_distance_m"])

    ttc = df["ttc_s"]
    dist = df["ped_distance_m"]

    cond_high = (ttc <= high_ttc) | (dist <= high_dist)
    cond_med = (~cond_high) & ((ttc <= med_ttc) | (dist <= med_dist))
    cond_low = (~cond_high) & (~cond_med) & ((ttc <= low_ttc) | (dist <= low_dist))

    df["risk_level"] = np.select(
        [cond_high, cond_med, cond_low],
        ["high", "medium", "low"],
        default="none",
    )
    df["risk_label"] = df["risk_level"].map(RISK_LEVEL_TO_INT).astype(int)
    return df


def ensure_chalmers_extracted(
    chalmers_dir: Path,
    chalmers_zip_path: Path | None,
    vehicle_files: Dict[str, str],
) -> None:
    """
    Ensure the Chalmers AVAS `.mat` files for the 3 vehicles exist in `data/raw/chalmers/`.
    If missing, extract them from `measurements.zip`.
    """
    chalmers_dir.mkdir(parents=True, exist_ok=True)
    missing = [fname for fname in vehicle_files.values() if not (chalmers_dir / fname).exists()]
    if not missing:
        return

    if chalmers_zip_path is None or not chalmers_zip_path.exists():
        raise FileNotFoundError(
            f"Missing Chalmers AVAS files {missing} in {chalmers_dir} and archive {chalmers_zip_path} not found."
        )

    with zipfile.ZipFile(chalmers_zip_path, "r") as zf:
        for member in zf.infolist():
            if member.filename.startswith("avas/") and not member.is_dir():
                out_file = chalmers_dir / Path(member.filename).name
                if not out_file.exists():
                    out_file.write_bytes(zf.read(member.filename))


def extract_single_vehicle_avas_profile(
    mat_path: Path,
    vehicle_key: str,
    window_duration_s: float = 0.5,
    envelope_frame_rate_hz: float = 200.0,
    pitch_freq_band_hz: Tuple[float, float] = (150.0, 4000.0),
    modulation_freq_band_hz: Tuple[float, float] = (1.0, 15.0),
    speed_bin_width_kmh: float = 1.0,
    max_lookup_speed_kmh: float = 30.0,
) -> pd.DataFrame:
    """
    Parse a Chalmers AVAS `.mat` (MATLAB v7.3 HDF5) file and compute speed-binned
    acoustic parameters:
      1. `volume_db`: Sound Pressure Level in dB re 20 uPa (`20 * log10(p_rms / 2e-5)`).
      2. `pitch_hz` : Spectral centroid frequency (Hz) within `pitch_freq_band_hz` (150-4000 Hz).
      3. `peak_freq_hz`: Dominant tonal peak frequency (Hz) within `pitch_freq_band_hz`.
      4. `repetition_rate_hz`: Amplitude-modulation / pulse repetition frequency (Hz)
         computed from the RMS envelope spectrum within `modulation_freq_band_hz` (1-15 Hz).
    """
    with h5py.File(mat_path, "r") as f:
        fs = int(f["fs"][0, 0])
        p_refs = f["p"][:, 0]
        v_refs = f["v"][:, 0]
        p_all = np.concatenate([f[r][0, :] for r in p_refs])
        v_all = np.concatenate([f[r][0, :] for r in v_refs])

    win_samples = int(round(window_duration_s * fs))
    num_wins = len(p_all) // win_samples
    p_wins = p_all[: num_wins * win_samples].reshape(num_wins, win_samples)
    v_wins = v_all[: num_wins * win_samples].reshape(num_wins, win_samples).mean(axis=1)

    # 1. Volume (SPL in dB re 20 uPa)
    p_rms = np.sqrt(np.mean(p_wins**2, axis=1))
    volume_db = 20.0 * np.log10(np.maximum(p_rms, 1e-9) / 2e-5)

    # 2. Pitch / Spectral Centroid & Dominant Tonal Frequency (Hz)
    freqs = np.fft.rfftfreq(win_samples, d=1.0 / fs)
    f_lo, f_hi = pitch_freq_band_hz
    band_mask = (freqs >= f_lo) & (freqs <= f_hi)
    hann_win = np.hanning(win_samples)
    mag_spec = np.abs(np.fft.rfft(p_wins * hann_win, axis=1))[:, band_mask]
    band_freqs = freqs[band_mask]

    pitch_centroid_hz = np.sum(mag_spec * band_freqs, axis=1) / np.maximum(np.sum(mag_spec, axis=1), 1e-12)
    peak_freq_hz = band_freqs[np.argmax(mag_spec, axis=1)]

    # 3. Repetition / Amplitude Modulation Rate (Hz) from sub-window RMS envelope
    env_step = max(1, int(round(fs / envelope_frame_rate_hz)))
    n_env_steps = win_samples // env_step
    env_signal = np.sqrt(
        np.mean(
            p_wins[:, : n_env_steps * env_step].reshape(num_wins, n_env_steps, env_step) ** 2,
            axis=2,
        )
    )
    env_zero_mean = env_signal - env_signal.mean(axis=1, keepdims=True)
    env_freqs = np.fft.rfftfreq(n_env_steps, d=env_step / float(fs))
    m_lo, m_hi = modulation_freq_band_hz
    mod_mask = (env_freqs >= m_lo) & (env_freqs <= m_hi)
    env_mag = np.abs(np.fft.rfft(env_zero_mean * np.hanning(n_env_steps), axis=1))[:, mod_mask]
    mod_freqs = env_freqs[mod_mask]
    repetition_rate_hz = np.sum(env_mag * mod_freqs, axis=1) / np.maximum(np.sum(env_mag, axis=1), 1e-12)

    raw_win_df = pd.DataFrame(
        {
            "speed_bin_kmh": np.clip(
                np.floor(v_wins / speed_bin_width_kmh) * speed_bin_width_kmh,
                0.0,
                max_lookup_speed_kmh,
            ).astype(int),
            "volume_db": volume_db,
            "pitch_hz": pitch_centroid_hz,
            "peak_freq_hz": peak_freq_hz,
            "repetition_rate_hz": repetition_rate_hz,
        }
    )

    # Aggregate mean per 1 km/h speed bin and linearly interpolate any empty speed bins up to 30 km/h
    grouped = raw_win_df.groupby("speed_bin_kmh", as_index=False).mean()
    full_grid = pd.DataFrame({"speed_bin_kmh": np.arange(0, int(max_lookup_speed_kmh) + 1, int(speed_bin_width_kmh))})
    merged = full_grid.merge(grouped, on="speed_bin_kmh", how="left")
    merged[["volume_db", "pitch_hz", "peak_freq_hz", "repetition_rate_hz"]] = (
        merged[["volume_db", "pitch_hz", "peak_freq_hz", "repetition_rate_hz"]]
        .interpolate(method="linear")
        .bfill()
        .ffill()
    )

    return merged.rename(
        columns={
            "volume_db": f"{vehicle_key}_volume_db",
            "pitch_hz": f"{vehicle_key}_pitch_hz",
            "peak_freq_hz": f"{vehicle_key}_peak_freq_hz",
            "repetition_rate_hz": f"{vehicle_key}_repetition_rate_hz",
        }
    )


def load_chalmers_avas_profiles(
    config: Dict[str, Any],
) -> pd.DataFrame:
    """
    Load and combine speed-indexed acoustic profiles for all 3 Chalmers EVs:
      - `tesla_model_y` (Vehicle A: Tesla Model Y)
      - `vw_id3`        (Vehicle B: VW ID.3)
      - `nissan_leaf`   (Vehicle C: Nissan Leaf)
    """
    data_cfg = config["data"]
    chalmers_cfg = data_cfg["chalmers"]
    chalmers_dir = Path(data_cfg["chalmers_dir"])
    chalmers_zip_path = Path(data_cfg["chalmers_zip_path"]) if data_cfg.get("chalmers_zip_path") else None
    vehicle_files: Dict[str, str] = chalmers_cfg["vehicles"]

    ensure_chalmers_extracted(chalmers_dir, chalmers_zip_path, vehicle_files)

    profile_dfs = []
    for veh_key, mat_filename in vehicle_files.items():
        mat_path = chalmers_dir / mat_filename
        prof_df = extract_single_vehicle_avas_profile(
            mat_path=mat_path,
            vehicle_key=veh_key,
            window_duration_s=float(chalmers_cfg.get("window_duration_s", 0.5)),
            envelope_frame_rate_hz=float(chalmers_cfg.get("envelope_frame_rate_hz", 200.0)),
            pitch_freq_band_hz=tuple(chalmers_cfg.get("pitch_freq_band_hz", [150.0, 4000.0])),
            modulation_freq_band_hz=tuple(chalmers_cfg.get("modulation_freq_band_hz", [1.0, 15.0])),
            speed_bin_width_kmh=float(chalmers_cfg.get("speed_bin_width_kmh", 1.0)),
            max_lookup_speed_kmh=float(chalmers_cfg.get("max_lookup_speed_kmh", 30.0)),
        )
        profile_dfs.append(prof_df)

    combined = profile_dfs[0]
    for df_next in profile_dfs[1:]:
        combined = combined.merge(df_next, on="speed_bin_kmh", how="inner")

    # Compute the multi-vehicle mean Chalmers acoustic profile at each speed bin
    combined["chalmers_mean_volume_db"] = combined[
        ["tesla_model_y_volume_db", "vw_id3_volume_db", "nissan_leaf_volume_db"]
    ].mean(axis=1)
    combined["chalmers_mean_pitch_hz"] = combined[
        ["tesla_model_y_pitch_hz", "vw_id3_pitch_hz", "nissan_leaf_pitch_hz"]
    ].mean(axis=1)
    combined["chalmers_mean_repetition_rate_hz"] = combined[
        ["tesla_model_y_repetition_rate_hz", "vw_id3_repetition_rate_hz", "nissan_leaf_repetition_rate_hz"]
    ].mean(axis=1)

    return combined


def merge_chalmers_targets(
    pie_df: pd.DataFrame,
    chalmers_profiles_df: pd.DataFrame,
    max_lookup_speed_kmh: float = 30.0,
) -> pd.DataFrame:
    """
    Merge Chalmers speed-dependent AVAS characteristics onto each PIE row at the
    matching ego-vehicle speed (`speed_bin_kmh`), and compute the adaptive target
    warning parameters (`target_volume_db`, `target_pitch_hz`, `target_repetition_rate_hz`).

    How Target Warning Parameters Are Grounded in Chalmers Measurements (Viva Explanation):
    ---------------------------------------------------------------------------------------
    1. Every row is matched by `speed_bin_kmh = clip(round(ego_speed_kmh), 0, 30)` to the
       real measured Chalmers AVAS table containing all 3 production EVs at that exact speed:
         - Nissan Leaf (quietest measured AVAS profile: ~77–85 dB, ~926–1036 Hz centroid)
         - VW ID.3     (mid-range measured AVAS profile: ~92–106 dB, ~817–1221 Hz centroid)
         - Tesla Model Y (loudest/most urgent measured AVAS profile: ~100–111 dB, ~1050–1172 Hz centroid)
    2. Rather than playing a constant tone regardless of pedestrian presence, our adaptive AVAS
       selects/interpolates across the measured Chalmers vehicle acoustic tiers at the matching
       ego speed based on the situational risk level and continuous TTC/intention urgency:
         - `none`   (risk 0): Quiet standby baseline anchored to Nissan Leaf minimum measured level
         - `low`    (risk 1): Nissan Leaf measured speed curve
         - `medium` (risk 2): Multi-vehicle mean / VW ID.3 measured speed curve
         - `high`   (risk 3): Tesla Model Y high-output measured speed curve
       Within each tier, continuous proximity/intention urgency (`intention_prob` and inverse TTC)
       smoothly interpolates between the lower and upper measured Chalmers bounds at that speed.
    """
    df = pie_df.copy()
    df["speed_bin_kmh"] = np.clip(np.rint(df["ego_speed_kmh"]), 0, int(max_lookup_speed_kmh)).astype(int)

    df = df.merge(chalmers_profiles_df, on="speed_bin_kmh", how="left")

    # Continuous urgency factor in [0, 1] combining TTC proximity and pedestrian crossing intention
    ttc_urgency = 1.0 - np.clip(df["ttc_s"] / 60.0, 0.0, 1.0)
    intent_urgency = df["intention_prob"].fillna(0.5).clip(0.0, 1.0)
    urgency = (0.65 * ttc_urgency + 0.35 * intent_urgency).clip(0.0, 1.0)

    # Volume target (dB SPL) grounded in the 3 measured Chalmers vehicle curves at matching speed
    nissan_vol = df["nissan_leaf_volume_db"]
    mean_vol = df["chalmers_mean_volume_db"]
    vw_vol = df["vw_id3_volume_db"]
    tesla_vol = df["tesla_model_y_volume_db"]

    df["target_volume_db"] = np.select(
        [
            df["risk_level"] == "none",
            df["risk_level"] == "low",
            df["risk_level"] == "medium",
            df["risk_level"] == "high",
        ],
        [
            nissan_vol - 6.0 * (1.0 - urgency),
            nissan_vol + urgency * (mean_vol - nissan_vol),
            mean_vol + urgency * (vw_vol - mean_vol),
            vw_vol + urgency * (tesla_vol - vw_vol),
        ],
        default=mean_vol,
    )

    # Pitch target (Hz) grounded in the 3 measured Chalmers spectral centroid curves at matching speed
    p_min = np.minimum.reduce(
        [df["nissan_leaf_pitch_hz"], df["vw_id3_pitch_hz"], df["tesla_model_y_pitch_hz"]]
    )
    p_mid = df["chalmers_mean_pitch_hz"]
    p_max = np.maximum.reduce(
        [df["nissan_leaf_pitch_hz"], df["vw_id3_pitch_hz"], df["tesla_model_y_pitch_hz"]]
    )

    df["target_pitch_hz"] = np.select(
        [
            df["risk_level"] == "none",
            df["risk_level"] == "low",
            df["risk_level"] == "medium",
            df["risk_level"] == "high",
        ],
        [
            p_min,
            p_min + 0.5 * urgency * (p_mid - p_min),
            p_mid + 0.5 * urgency * (p_max - p_mid),
            p_mid + (0.5 + 0.5 * urgency) * (p_max - p_mid),
        ],
        default=p_mid,
    )

    # Repetition / modulation rate target (Hz) grounded in the 3 measured Chalmers envelope modulation curves
    r_min = np.minimum.reduce(
        [
            df["nissan_leaf_repetition_rate_hz"],
            df["vw_id3_repetition_rate_hz"],
            df["tesla_model_y_repetition_rate_hz"],
        ]
    )
    r_mid = df["chalmers_mean_repetition_rate_hz"]
    r_max = np.maximum.reduce(
        [
            df["nissan_leaf_repetition_rate_hz"],
            df["vw_id3_repetition_rate_hz"],
            df["tesla_model_y_repetition_rate_hz"],
        ]
    )

    df["target_repetition_rate_hz"] = np.select(
        [
            df["risk_level"] == "none",
            df["risk_level"] == "low",
            df["risk_level"] == "medium",
            df["risk_level"] == "high",
        ],
        [
            r_min,
            r_min + 0.5 * urgency * (r_mid - r_min),
            r_mid + 0.5 * urgency * (r_max - r_mid),
            r_mid + (0.5 + 0.5 * urgency) * (r_max - r_mid),
        ],
        default=r_mid,
    )

    return df


def split_by_pedestrian_track(
    df: pd.DataFrame,
    split_ratios: Dict[str, float],
    seed: int = 42,
) -> pd.DataFrame:
    """
    Split the dataset into `train`, `val`, and `test` strictly by pedestrian track ID (`ped_id`),
    NOT by individual rows, using the fixed random seed from `config.yaml`.

    Why Track-Level Splitting Matters (Viva Note):
    ----------------------------------------------
    Consecutive frames of the same pedestrian track are highly correlated in bounding-box size,
    distance, and ego-vehicle speed. A random row-level split would place frame `t` in `train`
    and frame `t+1` of the same pedestrian in `test`, causing severe data leakage and
    artificially inflated test accuracy. Grouping by `ped_id` guarantees that all frames of any
    pedestrian appear in exactly one split.
    """
    df = df.copy()
    train_ratio = float(split_ratios.get("train", 0.70))
    val_ratio = float(split_ratios.get("val", 0.15))
    test_ratio = float(split_ratios.get("test", 0.15))
    total_ratio = train_ratio + val_ratio + test_ratio
    train_ratio /= total_ratio
    val_ratio /= total_ratio

    # Stratify tracks by their dominant risk level so train/val/test have balanced risk distributions
    track_groups = (
        df.groupby("ped_id", as_index=False)
        .agg(max_risk=("risk_label", "max"))
        .sort_values("ped_id")
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(seed)
    track_to_split: Dict[str, str] = {}

    for _, grp in track_groups.groupby("max_risk"):
        ped_ids = grp["ped_id"].to_numpy().copy()
        rng.shuffle(ped_ids)
        n = len(ped_ids)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        for pid in ped_ids[:n_train]:
            track_to_split[pid] = "train"
        for pid in ped_ids[n_train : n_train + n_val]:
            track_to_split[pid] = "val"
        for pid in ped_ids[n_train + n_val :]:
            track_to_split[pid] = "test"

    df["split"] = df["ped_id"].map(track_to_split)
    return df


def load_or_cache_pie_boxes(config: Dict[str, Any]) -> pd.DataFrame:
    """
    Load PIE `boxes_df` from cache if available, otherwise parse XMLs via `load_pie_annotations`
    and cache for fast repeatable runs.
    """
    data_cfg = config["data"]
    cache_dir = Path(data_cfg.get("cache_dir", "data/processed/.cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "pie_boxes_df.pkl"

    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)

    _, _, _, boxes_df = load_pie_annotations(
        annotations_dir=data_cfg["pie_annotations_dir"],
        pie_zip_path=data_cfg.get("pie_zip_path"),
    )
    with open(cache_file, "wb") as f:
        pickle.dump(boxes_df, f, protocol=pickle.HIGHEST_PROTOCOL)
    return boxes_df


def print_dataset_summary(
    dataset_df: pd.DataFrame,
    chalmers_df: pd.DataFrame,
    calib: Dict[str, Any],
    outlier_stats: Dict[str, int],
    output_path: Path,
) -> None:
    """
    Print a comprehensive summary of the constructed AVAS training dataset:
    - Camera parameters and outlier filtering count
    - Chalmers 3-vehicle acoustic profile summary
    - Total row count and track-level split breakdown (verifying zero track overlap)
    - Risk-level class balance (overall and per split)
    - Feature and target warning parameter ranges (min, 5%, 25%, median, mean, std, 75%, 95%, max)
    """
    sep = "=" * 92
    subsep = "-" * 92

    print(sep)
    print("STAGE 1B: ADAPTIVE AVAS TRAINING DATASET SUMMARY")
    print(sep)

    print("\n[1] CAMERA CALIBRATION & SENSOR OUTLIER FILTERING")
    print(subsep)
    print(f"  Camera resolution (px)            : {calib['dim'][0]} x {calib['dim'][1]}")
    print(f"  Focal length (fx, fy) (px)        : fx={calib['fx']:.2f}, fy={calib['fy']:.2f}")
    print(f"  Camera mount height / pitch       : {calib['cam_height_mm']} mm / {calib['cam_pitch_deg']} deg")
    print(f"  OBD_speed outliers clipped (>120) : {outlier_stats['obd_outliers_clipped']:,} rows")
    print(f"  GPS_speed outliers clipped (>120) : {outlier_stats['gps_outliers_clipped']:,} rows")

    print("\n[2] CHALMERS AVAS 3-VEHICLE ACOUSTIC PROFILES BY SPEED (Sampled Every 5 km/h)")
    print(subsep)
    sample_speeds = chalmers_df[chalmers_df["speed_bin_kmh"].isin([0, 5, 10, 15, 20, 25, 30])]
    cols_chalmers = [
        "speed_bin_kmh",
        "tesla_model_y_volume_db",
        "tesla_model_y_pitch_hz",
        "tesla_model_y_repetition_rate_hz",
        "vw_id3_volume_db",
        "vw_id3_pitch_hz",
        "vw_id3_repetition_rate_hz",
        "nissan_leaf_volume_db",
        "nissan_leaf_pitch_hz",
        "nissan_leaf_repetition_rate_hz",
    ]
    print(sample_speeds[cols_chalmers].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    print("\n[3] DATASET ROW COUNT & TRACK-LEVEL SPLIT SUMMARY")
    print(subsep)
    total_rows = len(dataset_df)
    total_tracks = dataset_df["ped_id"].nunique()
    print(f"  Saved dataset path                : {output_path.as_posix()}")
    print(f"  Total training table rows         : {total_rows:,}")
    print(f"  Total unique pedestrian tracks    : {total_tracks:,}")

    # Verify zero track overlap between splits
    train_tracks = set(dataset_df.loc[dataset_df["split"] == "train", "ped_id"].unique())
    val_tracks = set(dataset_df.loc[dataset_df["split"] == "val", "ped_id"].unique())
    test_tracks = set(dataset_df.loc[dataset_df["split"] == "test", "ped_id"].unique())
    overlap_count = len(train_tracks & val_tracks) + len(train_tracks & test_tracks) + len(val_tracks & test_tracks)
    print(f"  Cross-split track ID overlap      : {overlap_count} tracks (strict track-level isolation)")

    for sp in ["train", "val", "test"]:
        sub = dataset_df[dataset_df["split"] == sp]
        n_tr = sub["ped_id"].nunique()
        print(
            f"    {sp:<5} split : {len(sub):>7,} rows ({100.0 * len(sub) / total_rows:>5.2f}%) | "
            f"{n_tr:>4,} tracks ({100.0 * n_tr / total_tracks:>5.2f}%)"
        )

    print("\n[4] RISK-LEVEL CLASS BALANCE")
    print(subsep)
    risk_rows = []
    for level in ["none", "low", "medium", "high"]:
        label_id = RISK_LEVEL_TO_INT[level]
        cnt = int((dataset_df["risk_level"] == level).sum())
        pct = 100.0 * cnt / total_rows
        tr_cnt = int(((dataset_df["split"] == "train") & (dataset_df["risk_level"] == level)).sum())
        va_cnt = int(((dataset_df["split"] == "val") & (dataset_df["risk_level"] == level)).sum())
        te_cnt = int(((dataset_df["split"] == "test") & (dataset_df["risk_level"] == level)).sum())
        risk_rows.append(
            {
                "risk_level": level,
                "risk_label": label_id,
                "total_rows": f"{cnt:,}",
                "percentage": f"{pct:.2f}%",
                "train_rows": f"{tr_cnt:,}",
                "val_rows": f"{va_cnt:,}",
                "test_rows": f"{te_cnt:,}",
            }
        )
    print(pd.DataFrame(risk_rows).to_string(index=False))

    print("\n[5] FEATURE & TARGET WARNING PARAMETER RANGES")
    print(subsep)
    feature_cols = [
        ("ego_speed_kmh", "Ego Speed (OBD, km/h)"),
        ("GPS_speed_kmh", "Ego Speed (GPS clipped, km/h)"),
        ("ego_speed_ms", "Ego Speed (OBD, m/s)"),
        ("ped_distance_m", "Approx. Ped Distance (m)"),
        ("relative_speed_ms", "Relative Closing Speed (m/s)"),
        ("ttc_s", "Time-To-Collision TTC (s)"),
        ("intention_prob", "Ped Intention Prob [0,1]"),
        ("target_volume_db", "Target Volume (dB SPL)"),
        ("target_pitch_hz", "Target Pitch / Centroid (Hz)"),
        ("target_repetition_rate_hz", "Target Repetition Rate (Hz)"),
    ]
    range_rows = []
    for col, desc in feature_cols:
        s = dataset_df[col].dropna()
        range_rows.append(
            {
                "Feature / Target": desc,
                "Min": f"{s.min():.2f}",
                "5%": f"{s.quantile(0.05):.2f}",
                "25%": f"{s.quantile(0.25):.2f}",
                "Median": f"{s.median():.2f}",
                "Mean": f"{s.mean():.2f}",
                "Std": f"{s.std():.2f}",
                "75%": f"{s.quantile(0.75):.2f}",
                "95%": f"{s.quantile(0.95):.2f}",
                "Max": f"{s.max():.2f}",
            }
        )
    print(pd.DataFrame(range_rows).to_string(index=False))
    print(sep)


def build_avas_dataset(config_path: str | Path = "config.yaml") -> pd.DataFrame:
    """
    Execute the complete Stage 1b dataset construction pipeline and save
    `data/processed/avas_dataset.csv`.
    """
    config = load_config(config_path)
    seed = int(config.get("seed", 42))
    data_cfg = config["data"]

    # 1. Load camera calibration parameters
    calib = load_camera_params(
        camera_params_path=Path(data_cfg["camera_params_path"]),
        pie_zip_path=Path(data_cfg["pie_zip_path"]) if data_cfg.get("pie_zip_path") else None,
    )

    # 2. Load PIE bounding-box + OBD records
    boxes_df = load_or_cache_pie_boxes(config)

    # 3. Filter/clip GPS_speed and OBD_speed outliers above 120 km/h
    boxes_df, outlier_stats = filter_speed_outliers(
        boxes_df,
        max_valid_speed_kmh=float(data_cfg.get("max_valid_speed_kmh", 120.0)),
    )

    # 4. Approximate pedestrian distance from bounding-box pixel height and camera focal length fy
    boxes_df["ped_distance_m"] = approximate_pedestrian_distance(
        boxes_df=boxes_df,
        focal_length_px=calib["fy"],
        assumed_height_m=float(data_cfg.get("assumed_pedestrian_height_m", 1.7)),
    )

    # 5. Compute consecutive-frame relative closing speed and Time-To-Collision (TTC)
    boxes_df = compute_kinematics_and_ttc(
        boxes_df=boxes_df,
        fps=float(data_cfg.get("fps", 30.0)),
        smoothing_window=int(data_cfg.get("distance_smoothing_window_frames", 5)),
        min_closing_speed_ms=float(data_cfg.get("min_closing_speed_ms", 0.1)),
        max_ttc_s=float(data_cfg.get("max_ttc_s", 60.0)),
    )

    # 6. Assign risk-level labels from TTC and distance thresholds in config.yaml
    boxes_df = assign_risk_labels(
        df=boxes_df,
        risk_thresholds=data_cfg["risk_thresholds"],
    )

    # 7. Load Chalmers AVAS acoustic profiles for Tesla Model Y, VW ID.3, and Nissan Leaf
    chalmers_df = load_chalmers_avas_profiles(config)
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    processed_dir.mkdir(parents=True, exist_ok=True)
    chalmers_df.to_csv(processed_dir / "chalmers_avas_speed_profiles.csv", index=False)

    # 8. Merge PIE features with Chalmers target warning parameters at matching ego speed
    merged_df = merge_chalmers_targets(
        pie_df=boxes_df,
        chalmers_profiles_df=chalmers_df,
        max_lookup_speed_kmh=float(data_cfg["chalmers"].get("max_lookup_speed_kmh", 30.0)),
    )

    # 9. Split by pedestrian track ID (not by row) into train/val/test
    merged_df = split_by_pedestrian_track(
        df=merged_df,
        split_ratios=data_cfg["split_ratios"],
        seed=seed,
    )

    # Select and order clean columns for the final training table
    output_columns = [
        "set_id",
        "video_id",
        "ped_id",
        "frame_id",
        "split",
        # Core kinematic & geometric features
        "ego_speed_kmh",
        "ego_speed_ms",
        "GPS_speed_kmh",
        "heading_angle",
        "bbox_w",
        "bbox_h",
        "ped_distance_m",
        "relative_speed_ms",
        "ttc_s",
        # Pedestrian behavioral context features
        "action",
        "look",
        "frame_cross",
        "track_crossing",
        "intention_prob",
        "occlusion",
        # Risk classification target
        "risk_level",
        "risk_label",
        # Chalmers-derived target warning parameters (regression targets)
        "target_volume_db",
        "target_pitch_hz",
        "target_repetition_rate_hz",
        # Per-vehicle Chalmers reference columns at matching ego speed
        "tesla_model_y_volume_db",
        "tesla_model_y_pitch_hz",
        "tesla_model_y_repetition_rate_hz",
        "vw_id3_volume_db",
        "vw_id3_pitch_hz",
        "vw_id3_repetition_rate_hz",
        "nissan_leaf_volume_db",
        "nissan_leaf_pitch_hz",
        "nissan_leaf_repetition_rate_hz",
    ]
    final_df = merged_df[output_columns]

    output_path = Path(data_cfg.get("output_dataset_path", "data/processed/avas_dataset.csv"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False, float_format="%.4f")

    print_dataset_summary(
        dataset_df=final_df,
        chalmers_df=chalmers_df,
        calib=calib,
        outlier_stats=outlier_stats,
        output_path=output_path,
    )

    return final_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build the Adaptive AVAS training dataset by merging PIE kinematics and Chalmers AVAS data."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to project configuration file (default: config.yaml).",
    )
    args = parser.parse_args()
    build_avas_dataset(args.config)


if __name__ == "__main__":
    main()
