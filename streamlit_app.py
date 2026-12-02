"""Streamlit demonstration of the exported EEG fatigue detection model."""
from pathlib import Path
import csv
import gc
import io
import json
import tempfile

import numpy as np
import streamlit as st
import torch

from inference_pipeline import (
    EEGGraphTransformerV2,
    LoadedFixedSelectorDeploymentWrapper,
    MASTER_40_CHANNELS,
    EXCLUDED_CHANNELS,
    load_cnt_with_training_alignment,
    preprocess_raw_data,
    extract_single_sequence_for_deployment,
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



def run_recordings(files, config, channels, wrapper, mean, std, sequence_index):
    """Process recordings sequentially so one bad file does not stop the batch."""
    results = []
    progress = st.progress(0, text="Preparing recordings...")
    with tempfile.TemporaryDirectory(prefix="eeg_fatigue_") as temp:
        for index, uploaded in enumerate(files):
            progress.progress(index / len(files), text=f"Processing {index + 1} of {len(files)}: {uploaded.name}")
            result = {
                "file": uploaded.name,
                "sequence_index": int(sequence_index),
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
    sequence_index = st.number_input(
        "Sequence index", min_value=0, value=0, step=1,
        help="The same index is used for each file. Index 0 begins at the start of the recording. Each sequence contains ten 2-second windows with 50% overlap; adjacent indices begin one second apart."
    )
    st.caption("One sequence is predicted per uploaded recording. The complete recording is preprocessed before the sequence is extracted.")
    if st.button("Analyse recordings", type="primary", disabled=not files):
        results = run_recordings(files, config, channels, wrapper, mean, std, sequence_index)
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
        st.download_button("Download results as CSV", data=results_csv(rows), file_name="eeg_fatigue_predictions.csv", mime="text/csv")
        st.info("Recording differences, missing channels and dataset shift may affect predictions. Model-only inference latency does not include preprocessing.")


if __name__ == "__main__":
    main()
