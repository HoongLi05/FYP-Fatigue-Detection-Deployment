"""Streamlit demonstration of the exported EEG fatigue detection model."""
from pathlib import Path
from collections import deque
import csv
import gc
import hashlib
import html
import io
import json
import tempfile
import time

import mne
import numpy as np
import pandas as pd
import streamlit as st
import torch

from inference_pipeline import (
    EEGGraphTransformerV2,
    LoadedFixedSelectorDeploymentWrapper,
    MASTER_40_CHANNELS,
    EXCLUDED_CHANNELS,
    WINDOW_SECONDS,
    WINDOW_OVERLAP,
    SEQUENCE_LENGTH,
    load_cnt_with_training_alignment,
    preprocess_raw_data,
    extract_single_sequence_for_deployment,
    extract_node_features,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
CHECKPOINT_PATH = MODEL_DIR / "final_proposed_5feature_40pct_selector_deployment.pt"
CONFIG_PATH = MODEL_DIR / "deployment_config.json"


@st.cache_resource
def load_model():
    """Load only the project's own trusted checkpoint, never an uploaded model."""
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    channels = [name for name in MASTER_40_CHANNELS if name not in EXCLUDED_CHANNELS]
    if len(channels) != config["full_input_channel_count"]:
        raise ValueError("The training channel template does not match the model configuration.")
    indices = config["selected_channel_indices"]
    if [channels[i] for i in indices] != config["selected_channel_names"]:
        raise ValueError("The selected-channel names and saved channel order do not match.")
    classifier = EEGGraphTransformerV2(
        num_nodes=config["selected_channel_count"],
        input_feature_dim=len(config["feature_indices"]),
    )
    wrapper = LoadedFixedSelectorDeploymentWrapper(
        classifier=classifier,
        selected_channel_indices=indices,
        selected_adjacency=checkpoint["selected_adjacency"],
        expected_input_channels=len(channels),
    )
    wrapper.load_state_dict(checkpoint["wrapper_state_dict"], strict=True)
    wrapper.eval()
    mean = torch.as_tensor(checkpoint["normalization_mean"], dtype=torch.float32)
    std = torch.as_tensor(checkpoint["normalization_std"], dtype=torch.float32).clamp_min(1e-6)
    return config, channels, wrapper, mean, std


def predict_file(path, config, channels, wrapper, mean, std, sequence_index):
    raw, used_format, missing = load_cnt_with_training_alignment(str(path))
    sampling_frequency = float(raw.info["sfreq"])
    duration = raw.n_times / sampling_frequency
    cleaned = preprocess_raw_data(raw)
    features = extract_single_sequence_for_deployment(cleaned, channels, sequence_index)
    inputs = (features[..., config["feature_indices"]].float() - mean) / std
    if not torch.isfinite(inputs).all():
        raise ValueError("Non-finite features were found after normalisation.")
    with torch.inference_mode():
        probabilities = torch.softmax(wrapper(inputs), dim=1)[0].cpu().numpy()
    return probabilities, used_format, missing, sampling_frequency, duration




def inspect_recording(uploaded):
    """Read CNT metadata and calculate the last index using extraction arithmetic."""
    with tempfile.TemporaryDirectory(prefix="eeg_header_") as temp:
        path = Path(temp) / "recording.cnt"
        path.write_bytes(uploaded.getbuffer())
        errors = []
        for data_format in ("int32", "int16"):
            try:
                raw = mne.io.read_raw_cnt(
                    str(path), data_format=data_format, recompute_n_samples=True,
                    preload=False, verbose=False
                )
                sfreq, n_samples = float(raw.info["sfreq"]), int(raw.n_times)
                raw.close()
                break
            except Exception as exc:
                errors.append(str(exc))
        else:
            raise ValueError("Unable to read the CNT header with int32 or int16 format.")
    window = int(round(WINDOW_SECONDS * sfreq))
    stride = int(round(window * (1.0 - WINDOW_OVERLAP)))
    if window <= 0 or stride <= 0:
        raise ValueError("Invalid sampling rate or window configuration.")
    required = (SEQUENCE_LENGTH - 1) * stride + window
    if n_samples < required:
        raise ValueError(f"Recording is too short: at least {required / sfreq:.2f} seconds are required.")
    return {
        "duration": n_samples / sfreq,
        "max_index": (n_samples - required) // stride,
        "step_seconds": stride / sfreq,
        "sequence_seconds": required / sfreq,
    }


def get_recording_metadata(files):
    """Cache header results in the current session, keyed by file content."""
    cache = st.session_state.setdefault("recording_header_cache", {})
    metadata, errors, digests = [], [], []
    for uploaded in files:
        digest = hashlib.sha256(uploaded.getbuffer()).hexdigest()
        digests.append(digest)
        try:
            if digest not in cache:
                cache[digest] = inspect_recording(uploaded)
            metadata.append(cache[digest])
        except Exception as exc:
            errors.append(f"{uploaded.name}: {exc}")
    return metadata, errors, digests


def choose_sequence_indices(metadata, selection, shared_index=0):
    """Select one valid sequence index per recording."""
    if selection == "First sequence":
        return [0 for item in metadata]
    if selection == "Middle sequence":
        return [item["max_index"] // 2 for item in metadata]
    if selection == "Last sequence":
        return [item["max_index"] for item in metadata]
    if selection == "Same index for all":
        if any(shared_index < 0 or shared_index > item["max_index"] for item in metadata):
            raise ValueError("The selected index is not available for every recording.")
        return [int(shared_index) for item in metadata]
    raise ValueError(f"Unknown sequence selection: {selection}")


def run_recordings(files, config, channels, wrapper, mean, std, sequence_indices, metadata):
    """Process recordings sequentially so one bad file does not stop the batch."""
    results = []
    progress = st.progress(0, text="Preparing recordings...")
    with tempfile.TemporaryDirectory(prefix="eeg_fatigue_") as temp:
        if len(files) != len(sequence_indices) or len(files) != len(metadata):
            raise ValueError("Each recording must have a sequence index and metadata.")
        for index, (uploaded, sequence_index, item) in enumerate(zip(files, sequence_indices, metadata)):
            start_seconds = sequence_index * item["step_seconds"]
            progress.progress(index / len(files), text=f"Processing {index + 1} of {len(files)}: {uploaded.name}")
            result = {
                "file": uploaded.name,
                "sequence_index": int(sequence_index),
                "start_seconds": round(start_seconds, 3),
                "end_seconds": round(start_seconds + item["sequence_seconds"], 3),
                "status": "Success",
                "prediction": "",
                "rest_probability": None,
                "fatigue_probability": None,
                "sampling_frequency_hz": None,
                "duration_seconds": None,
                "cnt_data_format": "",
                "missing_channels": "",
                "error": "",
            }
            path = Path(temp) / f"recording_{index}.cnt"
            try:
                path.write_bytes(uploaded.getbuffer())
                probs, fmt, missing, sfreq, duration = predict_file(
                    path, config, channels, wrapper, mean, std, int(sequence_index)
                )
                result.update({
                    "prediction": "Fatigue" if int(np.argmax(probs)) == 1 else "Rest",
                    "rest_probability": float(probs[0]),
                    "fatigue_probability": float(probs[1]),
                    "sampling_frequency_hz": sfreq,
                    "duration_seconds": round(duration, 2),
                    "cnt_data_format": fmt,
                    "missing_channels": ", ".join(missing),
                })
            except Exception as exc:
                result.update({"status": "Failed", "error": str(exc)})
            finally:
                path.unlink(missing_ok=True)
                gc.collect()
            results.append(result)
    progress.progress(1.0, text="Analysis complete")
    return results


def results_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")



def iter_playback_predictions(cleaned, channels, wrapper, mean, std, feature_indices):
    """Reuse overlapping feature windows while producing every sequence prediction."""
    sfreq = float(cleaned.info["sfreq"])
    data = cleaned.get_data(picks=channels)
    window = int(round(WINDOW_SECONDS * sfreq))
    stride = int(round(window * (1.0 - WINDOW_OVERLAP)))
    required = (SEQUENCE_LENGTH - 1) * stride + window
    if stride <= 0 or data.shape[1] < required:
        raise ValueError("Recording is too short for a complete sequence.")
    max_index = (data.shape[1] - required) // stride
    feature_windows = deque(maxlen=SEQUENCE_LENGTH)
    for window_index in range(max_index + SEQUENCE_LENGTH):
        start = window_index * stride
        feature_windows.append(extract_node_features(data[:, start:start + window], sfreq, channels))
        if len(feature_windows) < SEQUENCE_LENGTH:
            continue
        sequence_index = window_index - SEQUENCE_LENGTH + 1
        features = torch.as_tensor(np.stack(feature_windows), dtype=torch.float32).unsqueeze(0)
        inputs = (features[..., feature_indices] - mean) / std
        if not torch.isfinite(inputs).all():
            raise ValueError(f"Non-finite features at sequence {sequence_index}.")
        with torch.inference_mode():
            probabilities = torch.softmax(wrapper(inputs), dim=1)[0].cpu().numpy()
        start_sec = sequence_index * stride / sfreq
        yield {
            "sequence_index": sequence_index,
            "start_seconds": start_sec,
            "end_seconds": start_sec + required / sfreq,
            "prediction": "Fatigue" if int(np.argmax(probabilities)) == 1 else "Rest",
            "rest_probability": float(probabilities[0]),
            "fatigue_probability": float(probabilities[1]),
        }



def prepare_playback(uploaded):
    """Preprocess an uploaded recording once and retain it for this session."""
    metadata = inspect_recording(uploaded)
    with tempfile.TemporaryDirectory(prefix="eeg_playback_") as temp:
        path = Path(temp) / "recording.cnt"
        path.write_bytes(uploaded.getbuffer())
        raw, _, missing = load_cnt_with_training_alignment(str(path))
        cleaned = preprocess_raw_data(raw)
    return cleaned, metadata, missing


def playback_prediction(cleaned, channels, wrapper, mean, std, feature_indices, index, item):
    """Predict one chosen sequence using the existing deployment feature pipeline."""
    features = extract_single_sequence_for_deployment(cleaned, channels, index)
    inputs = (features[..., feature_indices].float() - mean) / std
    if not torch.isfinite(inputs).all():
        raise ValueError(f"Non-finite features at sequence {index}.")
    with torch.inference_mode():
        probabilities = torch.softmax(wrapper(inputs), dim=1)[0].cpu().numpy()
    start = index * item["step_seconds"]
    return {"sequence_index": index, "start_seconds": start,
            "end_seconds": start + item["sequence_seconds"],
            "prediction": "Fatigue" if int(np.argmax(probabilities)) == 1 else "Rest",
            "rest_probability": float(probabilities[0]),
            "fatigue_probability": float(probabilities[1])}


def playback_seek():
    """Seeking pauses so the requested position can be reviewed or resumed."""
    st.session_state["playback_playing"] = False
    st.session_state["playback_next"] = st.session_state["playback_cursor"]


@st.fragment(run_every=1.0)
def playback_controls(config, channels, wrapper, mean, std):
    state = st.session_state
    saved = state.get("playback_session")
    if not saved:
        return
    item = saved["metadata"]
    maximum = int(item["max_index"])
    if state.get("playback_playing", False):
        state["playback_cursor"] = min(state["playback_next"], maximum)
    if maximum:
        st.slider("Playback position (sequence index)", 0, maximum,
                  key="playback_cursor", on_change=playback_seek)
    else:
        st.caption("Only sequence index 0 is available.")
    index = int(state.get("playback_cursor", 0))
    start = index * item["step_seconds"]
    st.caption(f"Selected signal: {start:.2f}–{start + item['sequence_seconds']:.2f} seconds. Dragging pauses playback; press Resume to continue.")
    st.progress((index + 1) / (maximum + 1), text=f"Position: {index} / {maximum}")
    left, middle = st.columns(2)
    if left.button("Pause" if state.get("playback_playing", False) else "Start / Resume", key="play_toggle"):
        if state.get("playback_playing", False):
            state["playback_playing"] = False
            state["playback_next"] = index
        else:
            state["playback_playing"] = True
            state["playback_next"] = index
    if middle.button("Restart from beginning", key="play_restart"):
        state["playback_playing"] = True
        state["playback_next"] = 0
        saved["rows"] = {}
        st.rerun(scope="fragment")
    if state.get("playback_playing", False):
        try:
            if index not in saved["rows"]:
                saved["rows"][index] = playback_prediction(
                    saved["cleaned"], channels, wrapper, mean, std,
                    config["feature_indices"], index, item)
            state["playback_next"] = min(index + 1, maximum)
            if index == maximum:
                state["playback_playing"] = False
                st.success("Reached the end of the recording.")
        except Exception as exc:
            state["playback_playing"] = False
            state["playback_next"] = index
            st.error(f"Playback paused at sequence {index}: {exc}")
    row = saved["rows"].get(index)
    if row:
        a, b, c = st.columns(3)
        a.metric("Prediction", row["prediction"])
        b.metric("Rest probability", f"{row['rest_probability']:.1%}")
        c.metric("Fatigue probability", f"{row['fatigue_probability']:.1%}")
    else:
        st.caption("This position has not been analysed yet. Press Start / Resume.")
    rows = [saved["rows"][i] for i in sorted(saved["rows"])]
    if rows:
        st.line_chart(pd.DataFrame(rows).set_index("end_seconds")[["rest_probability", "fatigue_probability"]],
                      y_label="Probability", x_label="End of sequence (seconds)")
        summary = summarize_playback(rows)
        st.subheader("Summary of analysed sequences")
        if len(rows) < maximum + 1:
            st.warning(f"Partial coverage: {len(rows)} of {maximum + 1} sequences analysed. Skipped positions are not included.")
        st.markdown(f"### Majority prediction: {summary['majority']}")
        a, b, c = st.columns(3)
        a.metric("Rest predictions", f"{summary['rest']} / {summary['total']}")
        b.metric("Fatigue predictions", f"{summary['fatigue']} / {summary['total']}")
        c.metric("Unique sequences analysed", summary["total"])
        st.caption("Each index is counted once. Adjacent sequences overlap heavily; this is not an estimate of independent time spent in each state or a diagnosis.")
        report = playback_report_html([saved])
        st.download_button("Download playback report (HTML)", report,
                           file_name="eeg_playback_report.html", mime="text/html", key="download_playback_report")
        st.download_button("Download playback results as CSV", results_csv(rows),
                           file_name="eeg_playback_predictions.csv", mime="text/csv", key="download_playback_csv")


def summarize_playback(rows):
    """Summarize sequence-level labels; these are not independent time points."""
    rest = sum(row["prediction"] == "Rest" for row in rows)
    fatigue = sum(row["prediction"] == "Fatigue" for row in rows)
    if rest + fatigue != len(rows) or not rows:
        raise ValueError("Playback results must contain at least one Rest or Fatigue prediction.")
    majority = "Rest" if rest > fatigue else "Fatigue" if fatigue > rest else "Tie"
    return {"majority": majority, "rest": rest, "fatigue": fatigue, "total": len(rows)}



def playback_report_html(sessions):
    """Create a printable report with one section per recording."""
    sections = []
    for saved in sessions:
        rows = [saved["rows"][i] for i in sorted(saved["rows"])]
        if not rows:
            continue
        summary = summarize_playback(rows)
        total = saved["metadata"]["max_index"] + 1
        coverage = "Complete" if len(rows) == total else "Partial"
        missing = ", ".join(saved.get("missing", [])) or "None"
        table_rows = "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in (
                r["sequence_index"], f"{r['start_seconds']:.2f}", f"{r['end_seconds']:.2f}",
                r["prediction"], f"{r['rest_probability']:.2%}", f"{r['fatigue_probability']:.2%}")) + "</tr>"
            for r in rows
        )
        sections.append(f"""<section><h2>{html.escape(saved['file'])}</h2>
<p><b>Coverage:</b> {coverage} — {len(rows)} / {total} unique sequences. <b>Majority prediction:</b> {summary['majority']}.</p>
<p><b>Rest:</b> {summary['rest']} ({summary['rest']/summary['total']:.1%});
<b>Fatigue:</b> {summary['fatigue']} ({summary['fatigue']/summary['total']:.1%}).</p>
<p><b>Missing, zero-padded channels:</b> {html.escape(missing)}.</p>
<table><thead><tr><th>Index</th><th>Start (s)</th><th>End (s)</th><th>Prediction</th><th>Rest</th><th>Fatigue</th></tr></thead>
<tbody>{table_rows}</tbody></table></section>""")
    document = """<!doctype html><html><head><meta charset="utf-8"><title>EEG Playback Report</title>
<style>body{font-family:Arial,sans-serif;max-width:900px;margin:40px auto;line-height:1.45;color:#222}table{border-collapse:collapse;width:100%}th,td{border:1px solid #ccc;padding:6px;text-align:left}th{background:#eaf2fb}section{margin:30px 0} @media print{body{margin:1cm}}</style></head><body>
<h1>EEG Fatigue Detection — Playback Report</h1><p>Research demonstration using the exported GATv2-guided Graph-Transformer.</p>
<p><strong>Interpretation:</strong> Playback uses a complete preprocessed recording. Neighbouring sequences overlap heavily. Majority is based on analysed sequence predictions, not an independent estimate of time or a diagnosis. Skipped sequences are excluded.</p>""" + "".join(sections) + "</body></html>"
    return document.encode("utf-8")


def single_sequence_report_html(rows):
    """Create a printable report for single-sequence or batch inference."""
    headings = ["file", "status", "sequence_index", "start_seconds", "end_seconds",
                "prediction", "rest_probability", "fatigue_probability", "missing_channels", "error"]
    header = "".join(f"<th>{html.escape(h)}</th>" for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(row.get(h, '') if row.get(h) is not None else ''))}</td>" for h in headings) + "</tr>" for row in rows)
    return ("<!doctype html><html><head><meta charset='utf-8'><title>EEG Analysis Report</title>"
            "<style>body{font-family:Arial;margin:2em}table{border-collapse:collapse}th,td{border:1px solid #bbb;padding:6px}th{background:#eaf2fb}</style>"
            "</head><body><h1>EEG Fatigue Detection — Analysis Report</h1>"
            "<p>One selected sequence per recording; probabilities and labels are model outputs, not ground truth or a diagnosis.</p>"
            f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></body></html>").encode("utf-8")


def main():
    st.set_page_config(page_title="EEG Fatigue Detection", page_icon="🧠", layout="wide")
    st.title("🧠 EEG Fatigue Detection")
    st.write("Analyse a single EEG recording or a batch using the exported GATv2-guided Graph-Transformer.")
    st.caption("Research demonstration only. Results are not a clinical diagnosis or a real-time safety system.")
    try:
        config, channels, wrapper, mean, std = load_model()
    except Exception as exc:
        st.error(f"Unable to load the exported model: {exc}")
        st.stop()

    with st.sidebar:
        st.header("Model overview")
        st.success("Exported model loaded")
        st.metric("Input channels", "30 → 12 selected")
        st.metric("Input features", "5")
        st.write("**Selected channels**")
        st.caption(", ".join(config["selected_channel_names"]))
        st.markdown("**Input compatibility**")
        st.caption("Neuroscan .cnt recordings compatible with the training dataset's montage, channel names, reference and signal units.")
        st.caption("The model was trained on all 16 source subjects; predictions on those subjects do not measure unseen-subject performance.")

    st.subheader("1. Choose recordings")
    mode = st.radio("Input mode", ["Single recording", "Batch of recordings"], horizontal=True)
    if mode == "Single recording":
        uploaded = st.file_uploader("Upload one EEG recording (.cnt)", type=["cnt"], key="single_input")
        files = [uploaded] if uploaded is not None else []
    else:
        files = st.file_uploader("Upload EEG recordings (.cnt)", type=["cnt"], accept_multiple_files=True, key="batch_input")
    analysis_mode = st.radio("Analysis mode", ["Single-sequence analysis", "Simulated playback"], horizontal=True)
    if analysis_mode == "Simulated playback":
        st.info("Simulated playback of uploaded recordings, not live EEG. The full recording is preprocessed before playback. Each prediction covers about 11 seconds; adjacent sequences overlap.")
        if not files:
            st.session_state["playback_playing"] = False
            st.info("Upload recording(s) to prepare playback.")
            return
        if len(files) > 1:
            selected_file_index = st.selectbox("Recording to play", range(len(files)),
                format_func=lambda i: f"{i + 1}. {files[i].name}")
            st.caption("Play each recording separately. Predictions are retained in this session when you switch recordings.")
        else:
            selected_file_index = 0
        uploaded = files[selected_file_index]
        digest = hashlib.sha256(uploaded.getbuffer()).hexdigest()
        item_key = f"{mode}:{selected_file_index}:{uploaded.name}:{digest}"
        sessions = st.session_state.setdefault("playback_sessions", {})
        active_key = st.session_state.get("playback_active_key")
        if active_key != item_key:
            previous = sessions.get(active_key)
            if previous:
                previous["cursor"] = st.session_state.get("playback_cursor", 0)
                previous["next"] = st.session_state.get("playback_next", previous["cursor"])
                previous["cleaned"] = None
            st.session_state["playback_playing"] = False
            st.session_state["playback_active_key"] = item_key
            st.session_state["playback_cursor"] = sessions.get(item_key, {}).get("cursor", 0)
            st.session_state["playback_next"] = sessions.get(item_key, {}).get("next", 0)
        saved = sessions.get(item_key)
        if (not saved or saved.get("cleaned") is None) and st.button("Prepare recording", type="primary"):
            try:
                with st.spinner("Loading and preprocessing the selected recording..."):
                    cleaned, item, missing = prepare_playback(uploaded)
                if not saved:
                    saved = {"digest": digest, "file": uploaded.name, "metadata": item,
                             "missing": missing, "rows": {}, "cursor": 0, "next": 0}
                    sessions[item_key] = saved
                saved["cleaned"] = cleaned
            except Exception as exc:
                st.error(f"Could not prepare the recording: {exc}")
        if saved and saved.get("cleaned") is not None:
            st.session_state["playback_session"] = saved
            st.caption(f"Recording: {saved['file']}. Playback speed depends on processing and network performance.")
            if saved["missing"]:
                st.warning("Missing template channels were zero-padded: " + ", ".join(saved["missing"]))
            playback_controls(config, channels, wrapper, mean, std)
        elif saved:
            st.info("Prepare this recording again to resume. Previous predictions are retained.")
        current_keys = [f"{mode}:{i}:{file.name}:{hashlib.sha256(file.getbuffer()).hexdigest()}"
                        for i, file in enumerate(files)]
        analysed = [sessions[key] for key in current_keys if key in sessions and sessions[key]["rows"]]
        if mode == "Batch of recordings" and analysed:
            st.download_button("Download all analysed recordings report (HTML)",
                playback_report_html(analysed), file_name="eeg_batch_playback_report.html",
                mime="text/html", key="batch_playback_report")
            st.caption("The batch report includes recordings analysed in this browser session; coverage may be partial.")
        return
    sequence_index = 0
    valid_selection = False
    if not files:
        st.info("Upload recording(s) to see the available sequence range.")
    else:
        with st.spinner("Reading recording durations..."):
            metadata, header_errors, digests = get_recording_metadata(files)
        for error in header_errors:
            st.error(error)
        if not header_errors:
            maximum = min(item["max_index"] for item in metadata)
            slider_key = "sequence_" + hashlib.sha256(
                (mode + ":" + ":".join(digests)).encode("ascii")
            ).hexdigest()
            selection = "Same index for all"
            if mode == "Batch of recordings":
                selection = st.radio(
                    "Choose a sequence for each recording",
                    ["First sequence", "Middle sequence", "Last sequence", "Same index for all"],
                    help="First, middle and last are calculated separately for each recording."
                )
            if selection == "Same index for all":
                if maximum == 0:
                    st.info("Only sequence index 0 fits in all uploaded recording(s).")
                else:
                    sequence_index = st.slider(
                        "Sequence index", min_value=0, max_value=int(maximum),
                        value=0, step=1, key=slider_key,
                        help="The same index is used for each uploaded recording."
                    )
                if len(files) > 1:
                    st.caption("The maximum index is the highest valid index shared by every recording.")
            sequence_indices = choose_sequence_indices(metadata, selection, sequence_index)
            if mode == "Single recording":
                start = sequence_indices[0] * metadata[0]["step_seconds"]
                end = start + metadata[0]["sequence_seconds"]
                st.caption(f"Selected signal: {start:.2f}–{end:.2f} seconds of {metadata[0]['duration']:.2f} seconds.")
            else:
                preview = []
                for file, item, selected in zip(files, metadata, sequence_indices):
                    start = selected * item["step_seconds"]
                    preview.append({
                        "File": file.name,
                        "Recording duration (s)": round(item["duration"], 2),
                        "Sequence index": selected,
                        "Start (s)": round(start, 2),
                        "End (s)": round(start + item["sequence_seconds"], 2),
                    })
                st.dataframe(preview, hide_index=True, use_container_width=True)
                st.caption("Middle selects the lower middle index when there are two equally central choices.")
            valid_selection = True
    st.caption("The complete recording is preprocessed before one selected sequence is extracted per file.")
    if st.button("Analyse recordings", type="primary", disabled=not valid_selection):
        results = run_recordings(files, config, channels, wrapper, mean, std, sequence_indices, metadata)
        st.session_state["inference_results"] = results
        st.session_state["inference_mode"] = mode

    if "inference_results" in st.session_state:
        rows = st.session_state["inference_results"]
        st.subheader("2. Results")
        st.caption("Showing the most recently analysed files. Probabilities are model outputs, not ground-truth labels.")
        successes = [row for row in rows if row["status"] == "Success"]
        failures = [row for row in rows if row["status"] == "Failed"]
        if len(rows) == 1 and successes:
            row = successes[0]
            st.markdown(f"### Prediction: {row['prediction']}")
            left, right = st.columns(2)
            left.metric("Rest probability", f"{row['rest_probability']:.1%}")
            right.metric("Fatigue probability", f"{row['fatigue_probability']:.1%}")
            st.caption(f"{row['file']} · sequence {row['sequence_index']} · {row['sampling_frequency_hz']:g} Hz · {row['duration_seconds']:.1f} seconds")
        else:
            a, b, c = st.columns(3)
            a.metric("Files processed", len(rows))
            b.metric("Successful", len(successes))
            c.metric("Failed", len(failures))
        st.dataframe(rows, hide_index=True, use_container_width=True)
        for row in successes:
            if row["missing_channels"]:
                st.warning(f"{row['file']}: missing channels were zero-padded: {row['missing_channels']}. Missing modelling channels may affect the result.")
        for row in failures:
            st.error(f"{row['file']}: {row['error']}")
        st.download_button("Download analysis report (HTML)", data=single_sequence_report_html(rows),
                           file_name="eeg_analysis_report.html", mime="text/html")
        st.download_button("Download results as CSV", data=results_csv(rows), file_name="eeg_fatigue_predictions.csv", mime="text/csv")
        st.info("Recording differences, missing channels and dataset shift may affect predictions. Model-only inference latency does not include preprocessing.")


if __name__ == "__main__":
    main()

