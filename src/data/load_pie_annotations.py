"""
PIE Dataset Annotation Loader (Annotations Only — No Video Processing).

This module parses the Pedestrian Intention Estimation (PIE) XML annotations
located in `data/raw/pie/annotations/`:
1. `*_annt.xml`       -> Per-frame pedestrian bounding boxes [xtl, ytl, xbr, ybr]
                         and frame-level behavior labels (cross, action, look, gesture, occlusion).
2. `*_attributes.xml` -> Track-level pedestrian crossing labels (-1, 0, 1),
                         human-annotated intention probabilities [0.0, 1.0],
                         and key frame timestamps (exp_start_point, critical_point, crossing_point).
3. `*_obd.xml`        -> Per-frame ego-vehicle telemetry from the On-Board Diagnostics (OBD)
                         and GPS sensors (OBD_speed, GPS_speed, latitude, longitude, heading_angle,
                         3-axis acceleration, 3-axis gyroscope, pitch, roll, yaw).

Viva / Educational Notes:
- Why annotations only? Processing raw 1080p@30fps video requires ~1-3 TB of disk space.
  For an adaptive AVAS system, kinematics (bounding box trajectories, ego-vehicle speed/heading)
  and pedestrian behavioral cues (looking, intention_prob, crossing state) extracted from XML
  provide the exact geometric and risk features needed for acoustic alerting.
- Speed units: Both `OBD_speed` and `GPS_speed` in PIE are recorded in km/h.
"""

from __future__ import annotations

import argparse
import io
import random
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


# Scalar mappings matching the official PIE dataset interface (pie_data.py)
CROSS_FRAME_MAP = {
    "not-crossing": 0,
    "crossing": 1,
    "crossing-irrelevant": -1,
}

ACTION_FRAME_MAP = {
    "standing": 0,
    "walking": 1,
}

LOOK_FRAME_MAP = {
    "not-looking": 0,
    "looking": 1,
}

OCCLUSION_MAP = {
    "none": 0,
    "part": 1,
    "full": 2,
}

CROSSING_TRACK_LABELS = {
    1: "crossing (1)",
    0: "not-crossing (0)",
    -1: "irrelevant (-1)",
}


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """
    Load project configuration from `config.yaml` and set random seeds
    for reproducibility across NumPy and Python's built-in `random`.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_file.resolve()}")

    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    # Set fixed random seed as required by AGENTS.md
    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)

    return config


def ensure_annotations_extracted(
    annotations_dir: Path,
    pie_zip_path: Optional[Path] = None,
) -> None:
    """
    Ensure that the XML annotation files exist inside `annotations_dir`.
    If `annotations_dir` is missing or empty and `PIE-master.zip` is present,
    automatically extract `annotations.zip`, `annotations_attributes.zip`, and
    `annotations_vehicle.zip` into `annotations_dir/setXX/`.
    """
    existing_xmls = list(annotations_dir.rglob("*_annt.xml")) if annotations_dir.exists() else []
    if existing_xmls:
        return

    if pie_zip_path is None or not pie_zip_path.exists():
        raise FileNotFoundError(
            f"No `*_annt.xml` files found in {annotations_dir} and archive {pie_zip_path} does not exist."
        )

    print(f"[INFO] Extracting PIE XML annotations from {pie_zip_path} to {annotations_dir} ...")
    annotations_dir.mkdir(parents=True, exist_ok=True)

    inner_archives = [
        "annotations.zip",
        "annotations_attributes.zip",
        "annotations_vehicle.zip",
    ]
    with zipfile.ZipFile(pie_zip_path, "r") as outer_zip:
        for sub_name in inner_archives:
            sub_bytes = outer_zip.read(f"PIE-master/annotations/{sub_name}")
            with zipfile.ZipFile(io.BytesIO(sub_bytes), "r") as inner_zip:
                for member in inner_zip.infolist():
                    if member.is_dir():
                        continue
                    parts = Path(member.filename).parts
                    rel_path = Path(*parts[1:]) if len(parts) > 1 else Path(parts[0])
                    target_path = annotations_dir / rel_path
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with inner_zip.open(member) as src, open(target_path, "wb") as dst:
                        dst.write(src.read())


def _resolve_companion_xml(
    annotations_dir: Path,
    set_id: str,
    video_id: str,
    suffix: str,
    subfolder_name: str,
) -> Path:
    """
    Locate a companion XML file (`*_attributes.xml` or `*_obd.xml`) across
    common directory layouts:
      1. `data/raw/pie/annotations/<set_id>/<video_id>_<suffix>.xml`
      2. `data/raw/pie/annotations/<subfolder_name>/<set_id>/<video_id>_<suffix>.xml`
      3. `data/raw/pie/<subfolder_name>/<set_id>/<video_id>_<suffix>.xml`
    """
    filename = f"{video_id}_{suffix}.xml"
    candidates = [
        annotations_dir / set_id / filename,
        annotations_dir / subfolder_name / set_id / filename,
        annotations_dir.parent / subfolder_name / set_id / filename,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find {filename} for {set_id}/{video_id}. Checked: {[str(c) for c in candidates]}"
    )


def parse_pedestrian_attributes_xml(xml_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Parse `*_attributes.xml` for a single video clip.

    Returns a dictionary keyed by pedestrian ID (e.g., `'1_1_7'`) containing:
    - `crossing`: int (`1` = crossing, `0` = not crossing, `-1` = irrelevant)
    - `intention_prob`: float in `[0, 1]` (average human intention estimate prior to critical point)
    - `critical_point`: int (frame ID)
    - `crossing_point`: int (frame ID where pedestrian starts crossing, or last_frame - 3)
    - `exp_start_point`: int (starting frame ID for human intention experiment)
    - `age`, `gender`, `intersection`, `num_lanes`, `signalized`, `traffic_direction`
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    ped_attributes: Dict[str, Dict[str, Any]] = {}
    for ped_elem in root.findall("./pedestrian"):
        ped_id = ped_elem.get("id")
        if not ped_id:
            continue

        ped_attributes[ped_id] = {
            "ped_id": ped_id,
            "crossing": int(ped_elem.get("crossing", 0)),
            "intention_prob": float(ped_elem.get("intention_prob", 0.0)),
            "critical_point": int(ped_elem.get("critical_point", -1)),
            "crossing_point": int(ped_elem.get("crossing_point", -1)),
            "exp_start_point": int(ped_elem.get("exp_start_point", -1)),
            "age": ped_elem.get("age", "n/a"),
            "gender": ped_elem.get("gender", "n/a"),
            "intersection": ped_elem.get("intersection", "n/a"),
            "num_lanes": int(ped_elem.get("num_lanes", 0)),
            "signalized": ped_elem.get("signalized", "n/a"),
            "traffic_direction": ped_elem.get("traffic_direction", "n/a"),
        }

    return ped_attributes


def parse_vehicle_obd_xml(xml_path: Path) -> Dict[int, Dict[str, float]]:
    """
    Parse `*_obd.xml` for a single video clip.

    Returns a dictionary mapping `frame_id` (int) -> telemetry dictionary with:
    - `OBD_speed` (km/h)
    - `GPS_speed` (km/h)
    - `heading_angle` (degrees)
    - `latitude`, `longitude` (decimal degrees)
    - `accX`, `accY`, `accZ`, `gyroX`, `gyroY`, `gyroZ`, `pitch`, `roll`, `yaw`
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    vehicle_frames: Dict[int, Dict[str, float]] = {}
    for frame_elem in root.findall("./frame"):
        frame_id = int(frame_elem.get("id", -1))
        if frame_id < 0:
            continue

        vehicle_frames[frame_id] = {
            "OBD_speed": float(frame_elem.get("OBD_speed", 0.0)),
            "GPS_speed": float(frame_elem.get("GPS_speed", 0.0)),
            "heading_angle": float(frame_elem.get("heading_angle", 0.0)),
            "latitude": float(frame_elem.get("latitude", 0.0)),
            "longitude": float(frame_elem.get("longitude", 0.0)),
            "accX": float(frame_elem.get("accX", 0.0)),
            "accY": float(frame_elem.get("accY", 0.0)),
            "accZ": float(frame_elem.get("accZ", 0.0)),
            "gyroX": float(frame_elem.get("gyroX", 0.0)),
            "gyroY": float(frame_elem.get("gyroY", 0.0)),
            "gyroZ": float(frame_elem.get("gyroZ", 0.0)),
            "pitch": float(frame_elem.get("pitch", 0.0)),
            "roll": float(frame_elem.get("roll", 0.0)),
            "yaw": float(frame_elem.get("yaw", 0.0)),
        }

    return vehicle_frames


def parse_spatial_annotations_xml(
    xml_path: Path,
    set_id: str,
    video_id: str,
    ped_attributes: Dict[str, Dict[str, Any]],
    vehicle_frames: Dict[int, Dict[str, float]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Parse `*_annt.xml` for a single video clip and merge each pedestrian's
    per-frame bounding boxes with track-level intention/crossing attributes
    and per-frame ego-vehicle OBD telemetry.

    Note: Following the official PIE interface, `<box>` elements with
    `outside="1"` are skipped because the pedestrian is outside the camera view.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    num_frames_elem = root.find("./meta/task/size")
    width_elem = root.find("./meta/task/original_size/width")
    height_elem = root.find("./meta/task/original_size/height")

    video_meta = {
        "set_id": set_id,
        "video_id": video_id,
        "num_frames": int(num_frames_elem.text) if num_frames_elem is not None else len(vehicle_frames),
        "width": int(width_elem.text) if width_elem is not None else 1920,
        "height": int(height_elem.text) if height_elem is not None else 1080,
    }

    track_summaries: List[Dict[str, Any]] = []
    frame_records: List[Dict[str, Any]] = []

    for track_elem in root.findall("./track"):
        if track_elem.get("label") != "pedestrian":
            continue

        boxes = track_elem.findall("./box")
        if not boxes:
            continue

        # Extract pedestrian track ID from the first box's `id` attribute
        id_attr = boxes[0].find('./attribute[@name="id"]')
        if id_attr is None or not id_attr.text:
            continue
        ped_id = id_attr.text.strip()

        # Look up track-level crossing & intention attributes
        attr_info = ped_attributes.get(ped_id, {})
        track_crossing = attr_info.get("crossing", 0)
        intention_prob = attr_info.get("intention_prob", np.nan)
        critical_point = attr_info.get("critical_point", -1)
        crossing_point = attr_info.get("crossing_point", -1)
        exp_start_point = attr_info.get("exp_start_point", -1)

        valid_frames: List[int] = []
        track_speeds_obd: List[float] = []

        for box in boxes:
            # Skip bounding boxes marked as outside the frame (official PIE convention)
            if int(box.get("outside", "0")) == 1:
                continue

            frame_id = int(box.get("frame", -1))
            xtl = float(box.get("xtl", 0.0))
            ytl = float(box.get("ytl", 0.0))
            xbr = float(box.get("xbr", 0.0))
            ybr = float(box.get("ybr", 0.0))

            # Parse per-frame pedestrian behavioral attributes inside <box>
            box_attrs = {
                a.get("name"): (a.text.strip() if a.text else "")
                for a in box.findall("./attribute")
            }
            cross_str = box_attrs.get("cross", "not-crossing")
            action_str = box_attrs.get("action", "standing")
            look_str = box_attrs.get("look", "not-looking")
            gesture_str = box_attrs.get("gesture", "__undefined__")
            occlusion_str = box_attrs.get("occlusion", "none")

            # Fetch synchronized ego-vehicle OBD & GPS data for this frame
            veh = vehicle_frames.get(frame_id, {})
            obd_speed = veh.get("OBD_speed", np.nan)
            gps_speed = veh.get("GPS_speed", np.nan)
            heading_angle = veh.get("heading_angle", np.nan)
            latitude = veh.get("latitude", np.nan)
            longitude = veh.get("longitude", np.nan)

            valid_frames.append(frame_id)
            if not np.isnan(obd_speed):
                track_speeds_obd.append(obd_speed)

            frame_records.append(
                {
                    "set_id": set_id,
                    "video_id": video_id,
                    "ped_id": ped_id,
                    "frame_id": frame_id,
                    "xtl": xtl,
                    "ytl": ytl,
                    "xbr": xbr,
                    "ybr": ybr,
                    "bbox_w": xbr - xtl,
                    "bbox_h": ybr - ytl,
                    "occlusion": OCCLUSION_MAP.get(occlusion_str, 0),
                    "occlusion_label": occlusion_str,
                    "action": ACTION_FRAME_MAP.get(action_str, 0),
                    "action_label": action_str,
                    "look": LOOK_FRAME_MAP.get(look_str, 0),
                    "look_label": look_str,
                    "gesture_label": gesture_str,
                    "frame_cross": CROSS_FRAME_MAP.get(cross_str, 0),
                    "frame_cross_label": cross_str,
                    "track_crossing": track_crossing,
                    "intention_prob": intention_prob,
                    "critical_point": critical_point,
                    "crossing_point": crossing_point,
                    "exp_start_point": exp_start_point,
                    "OBD_speed_kmh": obd_speed,
                    "GPS_speed_kmh": gps_speed,
                    "heading_angle": heading_angle,
                    "latitude": latitude,
                    "longitude": longitude,
                }
            )

        if valid_frames:
            track_summaries.append(
                {
                    "set_id": set_id,
                    "video_id": video_id,
                    "ped_id": ped_id,
                    "num_track_frames": len(valid_frames),
                    "start_frame": min(valid_frames),
                    "end_frame": max(valid_frames),
                    "track_crossing": track_crossing,
                    "intention_prob": intention_prob,
                    "critical_point": critical_point,
                    "crossing_point": crossing_point,
                    "exp_start_point": exp_start_point,
                    "age": attr_info.get("age", "n/a"),
                    "gender": attr_info.get("gender", "n/a"),
                    "intersection": attr_info.get("intersection", "n/a"),
                    "signalized": attr_info.get("signalized", "n/a"),
                    "num_lanes": attr_info.get("num_lanes", 0),
                    "mean_obd_speed_kmh": float(np.mean(track_speeds_obd)) if track_speeds_obd else np.nan,
                }
            )

    video_meta["num_ped_tracks"] = len(track_summaries)
    video_meta["num_ped_boxes"] = len(frame_records)
    video_meta["num_annotated_frames"] = len({r["frame_id"] for r in frame_records})

    return video_meta, track_summaries, frame_records


def load_pie_annotations(
    annotations_dir: str | Path,
    pie_zip_path: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load all PIE XML annotations across all sets (`set01` .. `set06`).

    Returns four DataFrames:
    1. `videos_df`: Per-video frame counts and track counts.
    2. `tracks_df`: Per-pedestrian-track attributes, crossing/intention labels, and track length.
    3. `vehicle_df`: Per-frame ego-vehicle OBD speed, GPS speed, GPS coordinates, and heading across all videos.
    4. `boxes_df`: Per-frame pedestrian bounding boxes merged with ego-vehicle OBD and intention/crossing labels.
    """
    ann_path = Path(annotations_dir)
    zip_path = Path(pie_zip_path) if pie_zip_path else None
    ensure_annotations_extracted(ann_path, zip_path)

    # Discover all `setXX` directories inside `annotations_dir` (or nested `annotations/setXX`)
    search_root = ann_path / "annotations" if (ann_path / "annotations").is_dir() else ann_path
    set_dirs = sorted([d for d in search_root.iterdir() if d.is_dir() and d.name.startswith("set")])

    if not set_dirs:
        raise RuntimeError(f"No `setXX` directories found inside {search_root.resolve()}")

    all_videos: List[Dict[str, Any]] = []
    all_tracks: List[Dict[str, Any]] = []
    all_vehicle_frames: List[Dict[str, Any]] = []
    all_boxes: List[Dict[str, Any]] = []

    for set_dir in set_dirs:
        set_id = set_dir.name
        annt_files = sorted(set_dir.glob("*_annt.xml"))

        for annt_file in annt_files:
            video_id = annt_file.name.replace("_annt.xml", "")

            attr_file = _resolve_companion_xml(
                search_root, set_id, video_id, "attributes", "annotations_attributes"
            )
            obd_file = _resolve_companion_xml(
                search_root, set_id, video_id, "obd", "annotations_vehicle"
            )

            ped_attributes = parse_pedestrian_attributes_xml(attr_file)
            vehicle_frames = parse_vehicle_obd_xml(obd_file)

            # Record all video-level OBD frames for overall vehicle telemetry statistics
            for fid, veh_data in sorted(vehicle_frames.items()):
                all_vehicle_frames.append(
                    {
                        "set_id": set_id,
                        "video_id": video_id,
                        "frame_id": fid,
                        "OBD_speed_kmh": veh_data["OBD_speed"],
                        "GPS_speed_kmh": veh_data["GPS_speed"],
                        "heading_angle": veh_data["heading_angle"],
                        "latitude": veh_data["latitude"],
                        "longitude": veh_data["longitude"],
                        "accX": veh_data["accX"],
                        "accY": veh_data["accY"],
                        "accZ": veh_data["accZ"],
                        "yaw": veh_data["yaw"],
                        "pitch": veh_data["pitch"],
                        "roll": veh_data["roll"],
                    }
                )

            video_meta, track_summaries, frame_records = parse_spatial_annotations_xml(
                annt_file, set_id, video_id, ped_attributes, vehicle_frames
            )

            all_videos.append(video_meta)
            all_tracks.extend(track_summaries)
            all_boxes.extend(frame_records)

    videos_df = pd.DataFrame(all_videos)
    tracks_df = pd.DataFrame(all_tracks)
    vehicle_df = pd.DataFrame(all_vehicle_frames)
    boxes_df = pd.DataFrame(all_boxes)

    return videos_df, tracks_df, vehicle_df, boxes_df


def print_pie_summary(
    videos_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    vehicle_df: pd.DataFrame,
    boxes_df: pd.DataFrame,
    num_examples: int = 5,
) -> None:
    """
    Print a comprehensive summary of the loaded PIE annotations:
    1. Number of pedestrian tracks (overall, per set, and by crossing/intention label).
    2. Frame counts (total video frames, annotated frames, pedestrian bounding box instances, track length).
    3. Ego-vehicle speed distribution (OBD & GPS speed percentiles and speed bins).
    4. Example records (track-level and frame-level merged bounding box + OBD + intention records).
    """
    sep = "=" * 88
    subsep = "-" * 88

    print(sep)
    print("PIE DATASET ANNOTATIONS SUMMARY (ANNOTATIONS ONLY - NO VIDEO)")
    print(sep)

    # -------------------------------------------------------------------------
    # 1. Dataset Overview & Frame Counts
    # -------------------------------------------------------------------------
    total_sets = videos_df["set_id"].nunique()
    total_videos = len(videos_df)
    total_video_frames = int(videos_df["num_frames"].sum())
    total_obd_frames = len(vehicle_df)
    total_annotated_frames = int(videos_df["num_annotated_frames"].sum())
    total_ped_tracks = len(tracks_df)
    total_ped_boxes = len(boxes_df)

    print("\n[1] DATASET OVERVIEW & FRAME COUNTS")
    print(subsep)
    print(f"  Sets loaded                        : {total_sets} ({', '.join(sorted(videos_df['set_id'].unique()))})")
    print(f"  Video clips loaded                 : {total_videos}")
    print(f"  Total video frames (from XML meta) : {total_video_frames:,}")
    print(f"  Total ego-vehicle OBD frames       : {total_obd_frames:,}")
    print(f"  Frames with >=1 pedestrian bbox    : {total_annotated_frames:,} ({100.0 * total_annotated_frames / total_video_frames:.2f}% of all frames)")
    print(f"  Total pedestrian bounding boxes    : {total_ped_boxes:,}")
    print(f"  Total unique pedestrian tracks     : {total_ped_tracks:,}")

    # Per-set breakdown table
    set_summary = (
        videos_df.groupby("set_id", as_index=False)
        .agg(
            videos=("video_id", "count"),
            total_frames=("num_frames", "sum"),
            annotated_frames=("num_annotated_frames", "sum"),
            ped_tracks=("num_ped_tracks", "sum"),
            ped_bboxes=("num_ped_boxes", "sum"),
        )
    )
    print("\n  Per-Set Breakdown:")
    print(set_summary.to_string(index=False))

    # -------------------------------------------------------------------------
    # 2. Pedestrian Tracks, Crossing & Intention Labels
    # -------------------------------------------------------------------------
    print("\n[2] PEDESTRIAN TRACKS & CROSSING / INTENTION LABELS")
    print(subsep)
    track_len = tracks_df["num_track_frames"]
    print(
        f"  Track length (frames/pedestrian)   : "
        f"mean={track_len.mean():.1f}, std={track_len.std():.1f}, "
        f"min={track_len.min()}, median={track_len.median():.0f}, max={track_len.max()}"
    )

    print("\n  Track-Level Crossing Label Distribution (`_attributes.xml`):")
    for code, label_name in CROSSING_TRACK_LABELS.items():
        cnt = int((tracks_df["track_crossing"] == code).sum())
        pct = 100.0 * cnt / len(tracks_df) if len(tracks_df) else 0.0
        print(f"    {label_name:<20}: {cnt:>5,} tracks ({pct:>5.2f}%)")

    intent = tracks_df["intention_prob"].dropna()
    print("\n  Track-Level Intention Probability (`intention_prob` in [0, 1]):")
    print(
        f"    count={len(intent):,}, mean={intent.mean():.3f}, std={intent.std():.3f}, "
        f"min={intent.min():.3f}, 25%={intent.quantile(0.25):.3f}, "
        f"median={intent.median():.3f}, 75%={intent.quantile(0.75):.3f}, max={intent.max():.3f}"
    )

    print("\n  Frame-Level Behavior Labels Across All Pedestrian Bounding Boxes (`_annt.xml`):")
    for col, title in [
        ("frame_cross_label", "Per-Frame Crossing (`cross`)"),
        ("action_label", "Per-Frame Action (`action`)"),
        ("look_label", "Per-Frame Gaze/Looking (`look`)"),
        ("occlusion_label", "Per-Frame Occlusion (`occlusion`)"),
    ]:
        vc = boxes_df[col].value_counts()
        parts = [f"{k}: {v:,} ({100.0 * v / len(boxes_df):.1f}%)" for k, v in vc.items()]
        print(f"    {title:<34}: " + " | ".join(parts))

    # -------------------------------------------------------------------------
    # 3. Ego-Vehicle Speed & Telemetry Distribution (OBD Data)
    # -------------------------------------------------------------------------
    print("\n[3] EGO-VEHICLE SPEED & OBD TELEMETRY DISTRIBUTION")
    print(subsep)
    obd_all = vehicle_df["OBD_speed_kmh"]
    gps_all = vehicle_df["GPS_speed_kmh"]
    obd_ped = boxes_df["OBD_speed_kmh"]

    speed_stats_df = pd.DataFrame(
        {
            "Metric": ["Count", "Mean", "Std", "Min", "25%", "50% (Median)", "75%", "95%", "Max"],
            "OBD_speed All Frames (km/h)": [
                f"{len(obd_all):,}",
                f"{obd_all.mean():.2f}",
                f"{obd_all.std():.2f}",
                f"{obd_all.min():.2f}",
                f"{obd_all.quantile(0.25):.2f}",
                f"{obd_all.median():.2f}",
                f"{obd_all.quantile(0.75):.2f}",
                f"{obd_all.quantile(0.95):.2f}",
                f"{obd_all.max():.2f}",
            ],
            "OBD_speed All Frames (m/s)": [
                f"{len(obd_all):,}",
                f"{(obd_all / 3.6).mean():.2f}",
                f"{(obd_all / 3.6).std():.2f}",
                f"{(obd_all / 3.6).min():.2f}",
                f"{(obd_all / 3.6).quantile(0.25):.2f}",
                f"{(obd_all / 3.6).median():.2f}",
                f"{(obd_all / 3.6).quantile(0.75):.2f}",
                f"{(obd_all / 3.6).quantile(0.95):.2f}",
                f"{(obd_all / 3.6).max():.2f}",
            ],
            "GPS_speed All Frames (km/h)": [
                f"{len(gps_all):,}",
                f"{gps_all.mean():.2f}",
                f"{gps_all.std():.2f}",
                f"{gps_all.min():.2f}",
                f"{gps_all.quantile(0.25):.2f}",
                f"{gps_all.median():.2f}",
                f"{gps_all.quantile(0.75):.2f}",
                f"{gps_all.quantile(0.95):.2f}",
                f"{gps_all.max():.2f}",
            ],
            "OBD_speed Ped BBox Instances (km/h)": [
                f"{len(obd_ped):,}",
                f"{obd_ped.mean():.2f}",
                f"{obd_ped.std():.2f}",
                f"{obd_ped.min():.2f}",
                f"{obd_ped.quantile(0.25):.2f}",
                f"{obd_ped.median():.2f}",
                f"{obd_ped.quantile(0.75):.2f}",
                f"{obd_ped.quantile(0.95):.2f}",
                f"{obd_ped.max():.2f}",
            ],
        }
    )
    print(speed_stats_df.to_string(index=False))

    # Speed regime breakdown (particularly relevant for AVAS regulation bands, e.g., 0-20 km/h, 20-30 km/h)
    bins = [-0.01, 0.5, 10.0, 20.0, 30.0, 50.0, 120.0]
    labels = [
        "0 km/h (Stationary)",
        "0.5 - 10 km/h (Very Low Speed)",
        "10 - 20 km/h (AVAS Primary Zone)",
        "20 - 30 km/h (AVAS Transition Zone)",
        "30 - 50 km/h (Urban Cruising)",
        "> 50 km/h (Higher Speed)",
    ]
    speed_bins = pd.cut(obd_all, bins=bins, labels=labels)
    bin_counts = speed_bins.value_counts(sort=False)
    print("\n  Ego-Vehicle OBD Speed Regime Breakdown (All Frames):")
    for b_label, b_count in bin_counts.items():
        pct = 100.0 * b_count / len(obd_all)
        print(f"    {str(b_label):<36}: {b_count:>7,} frames ({pct:>5.2f}%)")

    print(
        f"\n  GPS & Heading Coverage (All Frames):\n"
        f"    Latitude range     : [{vehicle_df['latitude'].min():.6f}, {vehicle_df['latitude'].max():.6f}]\n"
        f"    Longitude range    : [{vehicle_df['longitude'].min():.6f}, {vehicle_df['longitude'].max():.6f}]\n"
        f"    Heading angle (deg): [{vehicle_df['heading_angle'].min():.2f}, {vehicle_df['heading_angle'].max():.2f}]"
    )

    # -------------------------------------------------------------------------
    # 4. Example Records
    # -------------------------------------------------------------------------
    print(f"\n[4] EXAMPLE RECORDS (Showing {num_examples} Track Records & {num_examples} Frame-Level BBox+OBD Records)")
    print(subsep)

    track_cols = [
        "set_id",
        "video_id",
        "ped_id",
        "num_track_frames",
        "start_frame",
        "end_frame",
        "track_crossing",
        "intention_prob",
        "critical_point",
        "crossing_point",
        "mean_obd_speed_kmh",
    ]
    print("\n  Example Pedestrian Track Summary Records:")
    print(tracks_df[track_cols].head(num_examples).to_string(index=False))

    box_cols = [
        "set_id",
        "video_id",
        "ped_id",
        "frame_id",
        "xtl",
        "ytl",
        "xbr",
        "ybr",
        "action_label",
        "look_label",
        "frame_cross_label",
        "intention_prob",
        "OBD_speed_kmh",
        "GPS_speed_kmh",
        "heading_angle",
        "latitude",
        "longitude",
    ]
    print("\n  Example Per-Frame Merged Pedestrian BBox + OBD + Intention Records:")
    # Sample evenly spaced or top records across different tracks for clear illustration
    sample_indices = np.linspace(0, len(boxes_df) - 1, num=min(num_examples, len(boxes_df)), dtype=int)
    print(boxes_df.iloc[sample_indices][box_cols].to_string(index=False))
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load PIE dataset XML annotations (bounding boxes, OBD telemetry, crossing/intention labels)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to project configuration YAML file (default: config.yaml).",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config.get("data", {})
    summary_cfg = config.get("summary", {})

    annotations_dir = Path(data_cfg.get("pie_annotations_dir", "data/raw/pie/annotations"))
    pie_zip_path = Path(data_cfg.get("pie_zip_path", "data/raw/pie/PIE-master.zip"))
    num_examples = int(summary_cfg.get("num_example_records", 5))

    videos_df, tracks_df, vehicle_df, boxes_df = load_pie_annotations(
        annotations_dir=annotations_dir,
        pie_zip_path=pie_zip_path,
    )
    print_pie_summary(
        videos_df=videos_df,
        tracks_df=tracks_df,
        vehicle_df=vehicle_df,
        boxes_df=boxes_df,
        num_examples=num_examples,
    )


if __name__ == "__main__":
    main()

