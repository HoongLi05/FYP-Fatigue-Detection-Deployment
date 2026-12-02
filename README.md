# EEG Fatigue Detection — Streamlit demo

This app loads the previously exported 12-channel Graph-Transformer model. It reads one or multiple compatible Neuroscan `.cnt` recordings, applies the notebook preprocessing and feature extraction, and predicts Rest or Fatigue for one selected sequence per recording. Batch results and errors can be downloaded as a CSV file.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Keep `streamlit_app.py`, `inference_pipeline.py`, and the `model/` directory together. No training or original notebook is required.

## Input and interpretation

The app uses the original 40-channel alignment template, followed by the same preprocessing and 30-channel order used by the notebook. Missing template channels are padded with zeros and reported; compatibility of channel names, reference, physical units, sampling rate, and acquisition conventions is still required. A selected sequence has ten overlapping 2-second windows. Index 0 uses the first approximately 11 seconds; adjacent indices start one second apart.

This is a research demonstration, not a medical or safety device. The exported model was trained on all 16 source subjects, so predictions on those subjects are not unseen-subject validation. Different datasets and equipment may produce unreliable results. Preprocessing and feature extraction are not included in model-only latency numbers.

Only the trusted model distributed with this project is loaded with PyTorch; do not replace it with an untrusted checkpoint.

## Streamlit Community Cloud

Push `streamlit_app.py`, `inference_pipeline.py`, `requirements.txt`, and the entire `model/` directory to the same GitHub repository. In Streamlit Community Cloud, select the repository and branch, then set the main file path to `streamlit_app.py`. Install dependencies through `requirements.txt`. The app does not upload files to the repository. Full-recording preprocessing is performed sequentially; large files and batches require more memory and processing time.
