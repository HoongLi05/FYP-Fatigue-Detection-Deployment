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

import altair as alt
import mne
import numpy as np
import pandas as pd
import streamlit as st
import torch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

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



def analyse_complete_recordings(files, config, channels, wrapper, mean, std):
    """Compute all sequences before presenting a recording-level summary."""
    results = []
    progress = st.progress(0, text="Preparing recordings...")
    with tempfile.TemporaryDirectory(prefix="eeg_full_analysis_") as temp:
        for file_index, uploaded in enumerate(files):
            rows = []
            item = {"recording_id": f"REC-{file_index + 1:03d}", "file": uploaded.name, "status": "Success", "error": "",
                    "rows": rows, "missing": [], "metadata": None}
            try:
                progress.progress(file_index / len(files), text=f"Preprocessing {file_index + 1}/{len(files)}: {uploaded.name}")
                path = Path(temp) / f"recording_{file_index}.cnt"
                path.write_bytes(uploaded.getbuffer())
                metadata = inspect_recording(uploaded)
                item["metadata"] = metadata
                raw, _, missing = load_cnt_with_training_alignment(str(path))
                item["missing"] = missing
                cleaned = preprocess_raw_data(raw)
                del raw
                for row in iter_playback_predictions(cleaned, channels, wrapper, mean, std, config["feature_indices"]):
                    rows.append(row)
                    if len(rows) % 10 == 0:
                        fraction = (file_index + len(rows) / (metadata["max_index"] + 1)) / len(files)
                        progress.progress(min(fraction, 1.0), text=f"Analysing {uploaded.name}: sequence {row['sequence_index']} / {metadata['max_index']}")
                if len(rows) != metadata["max_index"] + 1:
                    raise ValueError("Playback sequence count differs from the recording metadata.")
                del cleaned
            except Exception as exc:
                item["status"] = "Partial" if rows else "Failed"
                item["error"] = str(exc)
            finally:
                path = Path(temp) / f"recording_{file_index}.cnt"
                path.unlink(missing_ok=True)
                gc.collect()
            results.append(item)
    progress.progress(1.0, text="Analysis finished")
    return results


def create_pdf_report(results):
    """Build a printable report with per-recording summaries."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=(210 * mm, 297 * mm),
                            leftMargin=14 * mm, rightMargin=14 * mm,
                            topMargin=14 * mm, bottomMargin=14 * mm)
    styles = getSampleStyleSheet()
    story = [Paragraph("EEG Fatigue Detection: Analysis Report", styles["Title"]), Spacer(1, 8),
             Paragraph("Research demonstration. Predictions are model outputs, not ground-truth labels or diagnoses. The full recording was preprocessed before analysis; this is simulated playback, not live EEG.", styles["BodyText"]),
             Spacer(1, 6), Paragraph("Each sequence contains overlapping windows; neighbouring sequence predictions overlap heavily. Majority is the most frequent predicted label among analysed sequences, not an independent estimate of fatigue duration.", styles["BodyText"])]
    for item in results:
        rows = item["rows"]
        story.extend([Spacer(1, 12), Paragraph(html.escape(f"{item.get('recording_id', 'REC')} - {item['file']}"), styles["Heading2"])])
        total = item["metadata"]["max_index"] + 1 if item.get("metadata") else None
        coverage = f"{len(rows)} / {total}" if total else str(len(rows))
        story.append(Paragraph(f"Status: {html.escape(item['status'])} | Sequences analysed: {coverage}", styles["BodyText"]))
        if item.get("error"):
            story.append(Paragraph("Error: " + html.escape(item["error"]), styles["BodyText"]))
        missing = ", ".join(item.get("missing", [])) or "None"
        story.append(Paragraph("Missing zero-padded channels: " + html.escape(missing), styles["BodyText"]))
        if not rows:
            continue
        summary = summarize_playback(rows)
        story.append(Paragraph(f"Majority prediction: {summary['majority']} | Rest: {summary['rest']} ({summary['rest']/summary['total']:.1%}) | Fatigue: {summary['fatigue']} ({summary['fatigue']/summary['total']:.1%})", styles["BodyText"]))
    doc.build(story)
    return buffer.getvalue()


def player_seek():
    st.session_state["player_next"] = st.session_state["player_position"]


def player_start():
    st.session_state["player_playing"] = True
    st.session_state["player_next"] = st.session_state["player_position"]


def player_stop():
    st.session_state["player_playing"] = False
    st.session_state["player_next"] = st.session_state["player_position"]


@st.fragment(run_every=1.0)
def recorded_player():
    state = st.session_state
    selected = state.get("player_selected")
    if selected is None:
        return
    rows = state["complete_analysis_results"][selected]["rows"]
    if not rows:
        return
    last = len(rows) - 1
    if state.get("player_playing", False):
        state["player_position"] = min(state.get("player_next", 0), last)
    if last:
        st.slider("Position", min_value=0, max_value=last, key="player_position", on_change=player_seek,
                  help="Drag to seek to another sequence.")
    else:
        st.caption("Position: 0 (only one complete sequence)")
    position = int(state.get("player_position", 0))
    row = rows[position]
    st.caption(f"Sequence {row['sequence_index']} / {rows[-1]['sequence_index']} · {row['start_seconds']:.2f}–{row['end_seconds']:.2f} seconds")
    a, b = st.columns(2)
    a.button("Start", disabled=state.get("player_playing", False), on_click=player_start, key="player_start_button", type="primary")
    b.button("Stop", disabled=not state.get("player_playing", False), on_click=player_stop, key="player_stop_button")
    x, y, z = st.columns(3)
    x.metric("Prediction", row["prediction"])
    y.metric("Rest probability", f"{row['rest_probability']:.1%}")
    z.metric("Fatigue probability", f"{row['fatigue_probability']:.1%}")
    chart_data = pd.DataFrame(rows[:position + 1]).melt(
        id_vars=["sequence_index", "end_seconds"],
        value_vars=["rest_probability", "fatigue_probability"],
        var_name="Class", value_name="Probability"
    )
    chart_data["Class"] = chart_data["Class"].map({
        "rest_probability": "Rest", "fatigue_probability": "Fatigue"
    })
    start_time, end_time = float(rows[0]["end_seconds"]), float(rows[-1]["end_seconds"])
    if end_time <= start_time:
        end_time = start_time + 1.0
    base = alt.Chart(chart_data).encode(
        x=alt.X("end_seconds:Q", title="End of sequence (seconds)",
                scale=alt.Scale(domain=[start_time, end_time])),
        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("Class:N", scale=alt.Scale(domain=["Rest", "Fatigue"],
                        range=["#2563eb", "#ef4444"]))
    )
    lines = base.mark_line()
    current_points = base.transform_filter(alt.datum.sequence_index == row["sequence_index"]).mark_circle(size=90)
    cursor_data = pd.DataFrame({"end_seconds": [row["end_seconds"]]})
    cursor = alt.Chart(cursor_data).mark_rule(color="#64748b", strokeDash=[5, 4]).encode(x="end_seconds:Q")
    st.altair_chart(lines + current_points + cursor, use_container_width=True)
    st.caption("The chart shows predictions up to the current position. Drag Position to move forward or backward.")
    if state.get("player_playing", False):
        if position >= last:
            state["player_playing"] = False
            state["player_next"] = last
            st.rerun(scope="fragment")
        else:
            state["player_next"] = position + 1


def main():
    st.set_page_config(page_title="EEG Fatigue Detection", page_icon="🧠", layout="wide")
    st.title("🧠 EEG Fatigue Detection")
    st.write("Upload EEG recordings to view a summary, export a PDF report and replay sequence predictions.")
    st.caption("Research demonstration. Predictions are not clinical diagnoses or a real-time safety system.")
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
        st.caption("Selected channels: " + ", ".join(config["selected_channel_names"]))
        st.caption("Input: compatible Neuroscan .cnt recordings with the training montage, channel names, reference and units.")
        st.caption("The exported model was trained on all 16 source subjects. Predictions for those subjects are not unseen-subject evaluation.")
    mode = st.radio("Input mode", ["Single recording", "Batch of recordings"], horizontal=True)
    if mode == "Single recording":
        uploaded = st.file_uploader("Upload one EEG recording (.cnt)", type=["cnt"], key="single_input")
        files = [uploaded] if uploaded is not None else []
    else:
        files = st.file_uploader("Upload EEG recordings (.cnt)", type=["cnt"], accept_multiple_files=True, key="batch_input")
    st.info("The entire recording is preprocessed and every complete overlapping sequence is analysed before the summary and playback become available. This may take several minutes per recording.")
    if st.button("Analyse recording(s)", type="primary", disabled=not files):
        st.session_state["player_playing"] = False
        st.session_state["complete_analysis_results"] = analyse_complete_recordings(files, config, channels, wrapper, mean, std)
        st.session_state["analysis_files"] = [(f.name, hashlib.sha256(f.getbuffer()).hexdigest()) for f in files]
        st.session_state["player_selected"] = None
    results = st.session_state.get("complete_analysis_results")
    if not results:
        return
    current_files = [(f.name, hashlib.sha256(f.getbuffer()).hexdigest()) for f in files]
    if current_files != st.session_state.get("analysis_files"):
        st.session_state["player_playing"] = False
        st.warning("The selected recordings have changed. Analyse them to create a new report.")
        return
    st.subheader("1. Final summary")
    summary_rows = []
    playable = []
    for index, item in enumerate(results):
        rows = item["rows"]
        expected = item["metadata"]["max_index"] + 1 if item.get("metadata") else None
        summary = summarize_playback(rows) if rows else None
        summary_rows.append({"Recording ID": item["recording_id"], "File name": item["file"], "Status": item["status"],
            "Sequences analysed": f"{len(rows)} / {expected}" if expected else "0",
            "Majority prediction": summary["majority"] if summary else "Unavailable",
            "Rest sequences": summary["rest"] if summary else 0,
            "Rest (%)": round(100 * summary["rest"] / summary["total"], 1) if summary else None,
            "Fatigue sequences": summary["fatigue"] if summary else 0,
            "Fatigue (%)": round(100 * summary["fatigue"] / summary["total"], 1) if summary else None,
            "Error": item["error"]})
        if rows:
            playable.append(index)
        if item["missing"]:
            st.warning(f"{item['recording_id']} — {item['file']}: missing channels were zero-padded: {', '.join(item['missing'])}.")
    st.dataframe(summary_rows, hide_index=True, use_container_width=True)
    st.caption("Recording IDs are assigned in upload order for this analysis and distinguish files with the same name.")
    st.caption("Majority is based on predicted sequence counts. Consecutive sequences overlap heavily; this is not an independent estimate of time spent in a state. Partial or failed recordings are labelled above.")
    try:
        pdf = create_pdf_report(results)
        st.download_button("Download PDF report", pdf, file_name="eeg_fatigue_analysis_report.pdf", mime="application/pdf")
    except Exception as exc:
        st.error(f"Could not prepare PDF report: {exc}")
    if not playable:
        return
    st.subheader("2. Simulated playback")
    st.caption("Predictions have already been computed from the uploaded recording(s). Use Position to seek; Start and Stop control playback. This is not live EEG.")
    selected = st.selectbox("Recording to play", playable,
        format_func=lambda i: f"{results[i]['recording_id']} — {results[i]['file']} ({results[i]['status']})")
    if st.session_state.get("player_selected") != selected:
        st.session_state["player_selected"] = selected
        st.session_state["player_playing"] = False
        st.session_state["player_position"] = 0
        st.session_state["player_next"] = 0
    recorded_player()


if __name__ == "__main__":
    main()
