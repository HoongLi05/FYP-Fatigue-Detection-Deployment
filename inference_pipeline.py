"""Training-compatible offline EEG inference components from the research notebook."""
import os
import math
import numpy as np
import mne
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import welch

NUM_CLASSES = 2
DROPOUT = 0.30
ADAPTIVE_PHYSICAL_PRIOR = 0.85



MASTER_40_CHANNELS = [
    'HEOL', 'HEOR', 'FP1', 'FP2', 'VEOU', 'VEOL', 'F7', 'F3', 'FZ', 'F4', 'F8', 
    'FT7', 'FC3', 'FCZ', 'FC4', 'FT8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'TP7', 
    'CP3', 'CPZ', 'CP4', 'TP8', 'A1', 'T5', 'P3', 'PZ', 'P4', 'T6', 'A2', 
    'O1', 'OZ', 'O2', 'FT9', 'FT10', 'PO1', 'PO2'
]


EXCLUDED_CHANNELS = [
    "HEOL", "HEOR", "VEOU", "VEOL", "A1", "A2",
    "FT9", "FT10", "PO1", "PO2"
]
FEATURE_NAMES = [
    "de_delta",              # 0
    "de_theta",              # 1, retained in raw cache but excluded from model input
    "de_alpha",              # 2, retained in raw cache but excluded from model input
    "de_beta",               # 3, retained in raw cache but excluded from model input
    "hjorth_activity",       # 4
    "hjorth_mobility",       # 5
    "hjorth_complexity",     # 6
    "spectral_centroid",     # 7
    "spectral_entropy",      # 8
    "permutation_entropy",   # 9
    "delta_dasm"             # 10
]
WINDOW_SECONDS = 2.0
WINDOW_OVERLAP = 0.5
SEQUENCE_LENGTH = 10
SYMMETRIC_PAIRS = {
    "FP1": "FP2", "FP2": "FP1",
    "F7": "F8", "F8": "F7",
    "F3": "F4", "F4": "F3",
    "FT7": "FT8", "FT8": "FT7",
    "FC3": "FC4", "FC4": "FC3",
    "T3": "T4", "T4": "T3",
    "T7": "T8", "T8": "T7",
    "C3": "C4", "C4": "C3",
    "TP7": "TP8", "TP8": "TP7",
    "CP3": "CP4", "CP4": "CP3",
    "T5": "T6", "T6": "T5",
    "P7": "P8", "P8": "P7",
    "P3": "P4", "P4": "P3",
    "O1": "O2", "O2": "O1"
}


def compute_de(band_power):
    """
    Differential entropy of a Gaussian signal.

    DE = 0.5 * ln(2 * pi * e * sigma^2)

    Here, sigma^2 is approximated by integrated band power.
    """
    return 0.5 * np.log(2.0 * np.pi * np.e * band_power + 1e-12)


def de_to_band_power(de_value):
    """
    Recover approximate band power from differential entropy.

    If DE = 0.5 * ln(2 * pi * e * P), then:
    P = exp(2 * DE) / (2 * pi * e)
    """
    return np.exp(2.0 * de_value) / (2.0 * np.pi * np.e)


def compute_permutation_entropy(x, order=3, delay=1):
    """
    Normalized permutation entropy in the interval [0, 1].
    """
    n_patterns = len(x) - (order - 1) * delay

    if n_patterns <= 0:
        return 0.0

    patterns = np.column_stack(
        [x[i * delay:i * delay + n_patterns] for i in range(order)]
    )
    ranks = np.argsort(patterns, axis=1)
    weights = np.array([order ** i for i in range(order)])
    codes = ranks @ weights

    _, counts = np.unique(codes, return_counts=True)
    probabilities = counts / counts.sum()

    return float(
        -np.sum(probabilities * np.log2(probabilities + 1e-12))
        / np.log2(math.factorial(order))
    )


def extract_node_features(window, sfreq, channels):
    """
    Extract 11 features for every EEG channel.

    Output shape:
        [n_channels, 11]
    """
    freqs, psd = welch(
        window,
        fs=sfreq,
        nperseg=window.shape[-1],
        axis=-1
    )

    # NumPy >= 2.0 uses trapezoid; older NumPy versions use trapz.
    if hasattr(np, "trapezoid"):
        trapz_function = np.trapezoid
    else:
        trapz_function = np.trapz
    
    features = []

    # DE for delta, theta, alpha, and beta bands.
    frequency_bands = [
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 13.0),
        (13.0, 30.0)
    ]

    for fmin, fmax in frequency_bands:
        band_mask = (freqs >= fmin) & (freqs <= fmax)
        band_power = trapz_function(
            psd[:, band_mask],
            freqs[band_mask],
            axis=-1
        )
        features.append(compute_de(band_power))

    # Hjorth parameters and permutation entropy.
    hjorth_activity = []
    hjorth_mobility = []
    hjorth_complexity = []
    permutation_entropy = []

    for signal in window:
        first_derivative = np.diff(signal)
        second_derivative = np.diff(first_derivative)

        activity = np.var(signal)

        signal_std = np.std(signal) + 1e-12
        first_std = np.std(first_derivative) + 1e-12
        second_std = np.std(second_derivative) + 1e-12

        mobility = first_std / signal_std
        complexity = (second_std / first_std) / (mobility + 1e-12)

        hjorth_activity.append(activity)
        hjorth_mobility.append(mobility)
        hjorth_complexity.append(complexity)
        permutation_entropy.append(compute_permutation_entropy(signal))

    features.extend([
        np.asarray(hjorth_activity),
        np.asarray(hjorth_mobility),
        np.asarray(hjorth_complexity)
    ])

    # Broadband spectral centroid.
    spectral_centroid = (
        np.sum(freqs * psd, axis=-1)
        / (np.sum(psd, axis=-1) + 1e-12)
    )
    features.append(spectral_centroid)

    # Shannon spectral entropy.
    normalized_psd = psd / (np.sum(psd, axis=-1, keepdims=True) + 1e-12)
    spectral_entropy = -np.sum(
        normalized_psd * np.log2(normalized_psd + 1e-12),
        axis=-1
    )
    features.append(spectral_entropy)

    features.append(np.asarray(permutation_entropy))

    # Delta differential asymmetry score.
    delta_de = features[0]
    delta_dasm = np.zeros_like(delta_de)

    channel_to_index = {channel: idx for idx, channel in enumerate(channels)}

    for index, channel in enumerate(channels):
        paired_channel = SYMMETRIC_PAIRS.get(channel)

        if paired_channel in channel_to_index:
            paired_index = channel_to_index[paired_channel]
            delta_dasm[index] = delta_de[index] - delta_de[paired_index]

    features.append(delta_dasm)

    feature_matrix = np.stack(features, axis=1).astype(np.float32)

    if not np.isfinite(feature_matrix).all():
        raise ValueError("Feature extraction produced NaN or infinite values.")

    return feature_matrix


def interpolate_numeric_dropouts(raw):
    """
    Repair isolated NaN or infinity samples with linear interpolation.

    Channels with fewer than two valid samples are returned as bad channels.
    They are repaired later using spherical-spline interpolation when valid
    electrode locations are available.
    """
    raw.load_data()
    data = raw._data
    bad_channels = []

    for channel_index, channel_name in enumerate(raw.ch_names):
        signal = data[channel_index]
        valid_mask = np.isfinite(signal)

        if valid_mask.all():
            continue

        if valid_mask.sum() < 2:
            bad_channels.append(channel_name)
            data[channel_index] = np.zeros_like(signal)
            continue

        sample_indices = np.arange(signal.size)
        data[channel_index] = np.interp(
            sample_indices,
            sample_indices[valid_mask],
            signal[valid_mask]
        )

    return bad_channels


def detect_bad_channels_by_variance(raw):
    """
    Detect channels with abnormally low or high standard deviation.

    Frontal channels use a 10x median-SD threshold.
    Other scalp channels use a 5x median-SD threshold.
    """
    data = raw.get_data()
    channel_std = np.std(data, axis=1)

    positive_std = channel_std[
        np.isfinite(channel_std) & (channel_std > 1e-12)
    ]

    if positive_std.size == 0:
        return []

    median_std = np.median(positive_std)
    bad_channels = []

    for channel_name, channel_value in zip(raw.ch_names, channel_std):
        is_frontal = channel_name.upper().startswith(("FP", "AF", "F"))
        threshold_multiplier = 10.0 if is_frontal else 5.0

        if (
            not np.isfinite(channel_value)
            or channel_value <= 1e-12
            or channel_value > threshold_multiplier * median_std
        ):
            bad_channels.append(channel_name)

    return bad_channels


def get_positioned_channels(raw):
    """
    Return channels that have valid finite 3D positions after montage matching.
    """
    positioned_channels = []

    for channel_name, channel_info in zip(raw.ch_names, raw.info["chs"]):
        position = np.asarray(channel_info["loc"][:3], dtype=float)

        if np.isfinite(position).all() and np.linalg.norm(position) > 0:
            positioned_channels.append(channel_name)

    return positioned_channels


def median_repair_unpositioned_channels(raw, channels_to_repair):
    """
    Fallback repair for a bad channel without a valid montage coordinate.

    This should rarely be used. It avoids passing NaN positions into MNE's
    spherical-spline interpolation and is logged explicitly.
    """
    if not channels_to_repair:
        return

    channel_to_index = {
        channel_name: index
        for index, channel_name in enumerate(raw.ch_names)
    }

    valid_channels = [
        channel_name
        for channel_name in raw.ch_names
        if channel_name not in channels_to_repair
    ]

    if not valid_channels:
        raise RuntimeError("No valid channels remain for fallback channel repair.")

    valid_indices = [channel_to_index[channel] for channel in valid_channels]
    replacement_signal = np.median(raw._data[valid_indices], axis=0)

    for channel_name in channels_to_repair:
        raw._data[channel_to_index[channel_name]] = replacement_signal


def preprocess_raw_data(raw_obj):
    """
    Preprocess one raw EEG session.

    Steps:
    1. Remove non-EEG / excluded channels.
    2. Repair isolated numeric dropouts by linear interpolation.
    3. Detect bad channels using variance thresholds.
    4. Apply spherical-spline interpolation only to channels with valid
       electrode positions; use a transparent median fallback otherwise.
    5. Apply 50 Hz notch filtering.
    6. Apply a 0.15-40 Hz fourth-order IIR Butterworth filter.
    7. Apply common average reference.
    """
    raw_clean = raw_obj.copy().load_data()

    channels_to_drop = [
        channel
        for channel in EXCLUDED_CHANNELS
        if channel in raw_clean.ch_names
    ]

    if channels_to_drop:
        raw_clean.drop_channels(channels_to_drop)

    raw_clean.set_channel_types(
        {channel: "eeg" for channel in raw_clean.ch_names},
        verbose=False
    )

    # match_case=False correctly maps labels such as FP1 to standard Fp1
    # without changing the original channel names used elsewhere in the pipeline.
    raw_clean.set_montage(
        mne.channels.make_standard_montage("standard_1020"),
        match_case=False,
        on_missing="ignore",
        verbose=False
    )

    numeric_bad_channels = interpolate_numeric_dropouts(raw_clean)
    variance_bad_channels = detect_bad_channels_by_variance(raw_clean)

    all_bad_channels = sorted(
        set(raw_clean.info["bads"])
        | set(numeric_bad_channels)
        | set(variance_bad_channels)
    )

    positioned_channels = set(get_positioned_channels(raw_clean))

    spline_bad_channels = [
        channel
        for channel in all_bad_channels
        if channel in positioned_channels
    ]

    fallback_bad_channels = [
        channel
        for channel in all_bad_channels
        if channel not in positioned_channels
    ]

    # MNE spline interpolation requires enough valid positioned electrodes.
    good_positioned_channels = [
        channel
        for channel in positioned_channels
        if channel not in spline_bad_channels
    ]

    if spline_bad_channels and len(good_positioned_channels) >= 4:
        raw_clean.info["bads"] = spline_bad_channels

        try:
            raw_clean.interpolate_bads(
                reset_bads=True,
                mode="accurate",
                verbose=False
            )
        except (ValueError, np.linalg.LinAlgError) as error:
            print(
                "Warning: spherical-spline interpolation failed; "
                f"using median fallback for {spline_bad_channels}. Reason: {error}"
            )
            fallback_bad_channels.extend(spline_bad_channels)
            raw_clean.info["bads"] = []

    elif spline_bad_channels:
        fallback_bad_channels.extend(spline_bad_channels)
        raw_clean.info["bads"] = []

    if fallback_bad_channels:
        fallback_bad_channels = sorted(set(fallback_bad_channels))

        print(
            "Warning: median fallback was used for channels without usable "
            f"electrode positions: {fallback_bad_channels}"
        )

        median_repair_unpositioned_channels(
            raw_clean,
            fallback_bad_channels
        )

    raw_clean.info["bads"] = []

    raw_clean.notch_filter(
        freqs=50.0,
        verbose=False
    )

    raw_clean.filter(
        l_freq=0.15,
        h_freq=40.0,
        method="iir",
        iir_params={"order": 4, "ftype": "butter"},
        verbose=False
    )

    raw_clean.set_eeg_reference(
        ref_channels="average",
        projection=False,
        verbose=False
    )

    return raw_clean


class AdaptiveGraphTopology(nn.Module):
    """
    Learn edge weights only within the source-derived sparse graph.

    A_final = gamma * A_prior + (1 - gamma) * A_adaptive

    Unlike the previous V2 version, A_adaptive cannot create arbitrary
    all-to-all edges. It can only reweight the physical-functional edge union.
    """

    def __init__(
        self,
        num_nodes,
        embedding_dim=16,
        initial_prior_weight=ADAPTIVE_PHYSICAL_PRIOR
    ):
        super().__init__()

        if not 0.0 < initial_prior_weight < 1.0:
            raise ValueError(
                "initial_prior_weight must be strictly between 0 and 1."
            )

        self.num_nodes = num_nodes

        self.source_embedding = nn.Parameter(
            torch.empty(num_nodes, embedding_dim)
        )

        self.target_embedding = nn.Parameter(
            torch.empty(num_nodes, embedding_dim)
        )

        initial_logit = np.log(
            initial_prior_weight / (1.0 - initial_prior_weight)
        )

        self.prior_gate_logit = nn.Parameter(
            torch.tensor(
                initial_logit,
                dtype=torch.float32
            )
        )

        nn.init.xavier_uniform_(self.source_embedding)
        nn.init.xavier_uniform_(self.target_embedding)

    def forward(self, prior_adjacency):
        """
        Parameters
        ----------
        prior_adjacency : torch.Tensor
            Sparse hybrid physical-functional graph [nodes, nodes].

        Returns
        -------
        torch.Tensor
            Sparse, row-normalized adaptive graph [nodes, nodes].
        """
        if prior_adjacency.shape != (
            self.num_nodes,
            self.num_nodes
        ):
            raise ValueError(
                "Prior adjacency does not match adaptive graph node count."
            )

        prior = prior_adjacency.clamp_min(0.0)
        prior = prior / prior.sum(dim=1, keepdim=True).clamp_min(1e-8)

        # Only source-derived physical or functional edges are permitted.
        allowed_edges = prior > 0.0

        adaptive_logits = (
            self.source_embedding
            @ self.target_embedding.transpose(0, 1)
        ) / np.sqrt(self.source_embedding.shape[-1])

        # Hard mask: adaptive learning cannot turn the sparse prior into a
        # dense all-to-all graph.
        adaptive_logits = adaptive_logits.masked_fill(
            ~allowed_edges,
            -1e9
        )

        adaptive_graph = F.softmax(
            adaptive_logits,
            dim=-1
        )

        prior_weight = torch.sigmoid(self.prior_gate_logit)

        final_graph = (
            prior_weight * prior
            + (1.0 - prior_weight) * adaptive_graph
        )

        final_graph = final_graph * allowed_edges.float()

        return final_graph / final_graph.sum(
            dim=1,
            keepdim=True
        ).clamp_min(1e-8)


class ResidualAdaptiveGATv2Layer(nn.Module):
    """
    Sparse multi-head GATv2 layer with:
    - source-only physical-functional graph prior,
    - masked adaptive graph reweighting,
    - residual node updates,
    - layer normalization.
    """

    def __init__(
        self,
        hidden_dim,
        heads=4,
        dropout=DROPOUT
    ):
        super().__init__()

        if hidden_dim % heads != 0:
            raise ValueError(
                "hidden_dim must be divisible by the number of heads."
            )

        self.hidden_dim = hidden_dim
        self.heads = heads
        self.head_dim = hidden_dim // heads

        self.projection = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False
        )

        self.attention_vector = nn.Parameter(
            torch.empty(
                1,
                1,
                1,
                heads,
                self.head_dim
            )
        )

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        self.output_projection = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False
        )

        self.normalization = nn.LayerNorm(hidden_dim)

        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.xavier_uniform_(self.output_projection.weight)
        nn.init.xavier_uniform_(self.attention_vector)

    def forward(self, x, weighted_adjacency):
        """
        x : [batch, nodes, hidden_dim]
        weighted_adjacency : [nodes, nodes]
        """
        batch_size, num_nodes, hidden_dim = x.shape

        if hidden_dim != self.hidden_dim:
            raise ValueError("Unexpected hidden dimension in GATv2 layer.")

        if weighted_adjacency.shape != (num_nodes, num_nodes):
            raise ValueError("Adjacency dimensions do not match node count.")

        projected = self.projection(x).view(
            batch_size,
            num_nodes,
            self.heads,
            self.head_dim
        )

        receiver_features = projected.unsqueeze(2)
        source_features = projected.unsqueeze(1)

        attention_features = self.leaky_relu(
            receiver_features + source_features
        )

        attention_logits = (
            attention_features * self.attention_vector
        ).sum(dim=-1)

        allowed_edges = weighted_adjacency > 0.0

        # Non-zero graph weights operate as a prior bias among valid edges.
        graph_bias = torch.log(
            weighted_adjacency.clamp_min(1e-8)
        ).view(1, num_nodes, num_nodes, 1)

        masked_logits = (
            attention_logits + graph_bias
        ).masked_fill(
            ~allowed_edges.view(1, num_nodes, num_nodes, 1),
            -1e9
        )

        attention = F.softmax(
            masked_logits,
            dim=2
        )

        attention = self.dropout(attention)

        aggregated = torch.einsum(
            "bijh,bjhd->bihd",
            attention,
            projected
        )

        aggregated = aggregated.reshape(
            batch_size,
            num_nodes,
            hidden_dim
        )

        aggregated = self.output_projection(aggregated)

        output = self.normalization(
            x + self.dropout(F.elu(aggregated))
        )

        return output, attention


class EEGGraphTransformerV2(nn.Module):
    """
    Sparse Adaptive Graph-Transformer for binary EEG fatigue detection.

    Architecture
    ------------
    1. Source-only hybrid physical-functional sparse graph.
    2. Masked adaptive topology learning within valid graph edges.
    3. Two residual GATv2 spatial layers at each temporal step.
    4. Node-wise temporal Transformer preserving electrode identity.
    5. Explicit gated spatial-temporal fusion.
    6. Learnable channel-attention pooling instead of node mean pooling.
    """

    def __init__(
        self,
        num_nodes,
        input_feature_dim,
        sequence_length=SEQUENCE_LENGTH,
        num_classes=NUM_CLASSES,
        hidden_dim=128,
        heads=4,
        dropout=DROPOUT
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.sequence_length = sequence_length
        self.hidden_dim = hidden_dim

        self.input_projection = nn.Sequential(
            nn.Linear(input_feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout)
        )

        self.adaptive_topology = AdaptiveGraphTopology(
            num_nodes=num_nodes,
            embedding_dim=16
        )

        self.gat_layer_1 = ResidualAdaptiveGATv2Layer(
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout
        )

        self.gat_layer_2 = ResidualAdaptiveGATv2Layer(
            hidden_dim=hidden_dim,
            heads=heads,
            dropout=dropout
        )

        self.temporal_position_embedding = nn.Parameter(
            torch.zeros(
                1,
                sequence_length,
                hidden_dim
            )
        )

        nn.init.normal_(
            self.temporal_position_embedding,
            mean=0.0,
            std=0.02
        )

        temporal_encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=8,
            dim_feedforward=256,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu"
        )

        self.node_temporal_transformer = nn.TransformerEncoder(
            temporal_encoder_layer,
            num_layers=2
        )

        # Explicit spatial-temporal gated fusion.
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )

        # Learnable channel pooling.
        self.channel_attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ELU(),
            nn.Linear(64, num_classes)
        )

    def forward(
        self,
        x,
        adjacency,
        return_graph=False
    ):
        """
        x : [batch, time, nodes, features]
        adjacency : source-only hybrid sparse adjacency [nodes, nodes]
        """
        batch_size, sequence_length, num_nodes, _ = x.shape

        if sequence_length != self.sequence_length:
            raise ValueError(
                f"Expected sequence length {self.sequence_length}, "
                f"received {sequence_length}."
            )

        if num_nodes != self.num_nodes:
            raise ValueError(
                f"Expected {self.num_nodes} nodes, received {num_nodes}."
            )

        graph = self.adaptive_topology(adjacency)

        # Spatial graph encoding for every temporal step.
        spatial_features = self.input_projection(x)

        graph_input = spatial_features.reshape(
            batch_size * sequence_length,
            num_nodes,
            self.hidden_dim
        )

        graph_features, attention_1 = self.gat_layer_1(
            graph_input,
            graph
        )

        graph_features, attention_2 = self.gat_layer_2(
            graph_features,
            graph
        )

        graph_features = graph_features.view(
            batch_size,
            sequence_length,
            num_nodes,
            self.hidden_dim
        )

        # Preserve electrode identity during temporal modelling.
        temporal_input = graph_features.permute(
            0,
            2,
            1,
            3
        ).reshape(
            batch_size * num_nodes,
            sequence_length,
            self.hidden_dim
        )

        temporal_input = (
            temporal_input
            + self.temporal_position_embedding
        )

        temporal_output = self.node_temporal_transformer(
            temporal_input
        )

        # Temporal averaging occurs within each node only.
        temporal_node_features = temporal_output.mean(
            dim=1
        ).view(
            batch_size,
            num_nodes,
            self.hidden_dim
        )

        # Spatial branch summary over time, retaining each node.
        spatial_node_features = graph_features.mean(
            dim=1
        )

        fusion_gate = self.fusion_gate(
            torch.cat(
                [
                    spatial_node_features,
                    temporal_node_features
                ],
                dim=-1
            )
        )

        fused_node_features = (
            fusion_gate * temporal_node_features
            + (1.0 - fusion_gate) * spatial_node_features
        )

        # No unconditional node mean pooling.
        channel_scores = self.channel_attention(
            fused_node_features
        ).squeeze(-1)

        channel_weights = F.softmax(
            channel_scores,
            dim=1
        )

        brain_representation = torch.sum(
            channel_weights.unsqueeze(-1) * fused_node_features,
            dim=1
        )

        logits = self.classifier(brain_representation)

        if return_graph:
            return logits, {
                "adaptive_adjacency": graph,
                "gat_attention_layer_1": attention_1,
                "gat_attention_layer_2": attention_2,
                "channel_weights": channel_weights
            }

        return logits


class LoadedFixedSelectorDeploymentWrapper(nn.Module):
    """
    Input:
        [batch, sequence, 30 channels, 5 features]

    Runtime:
        30-channel input -> fixed selected 12 channels -> Proposed classifier
    """

    def __init__(
        self,
        classifier,
        selected_channel_indices,
        selected_adjacency,
        expected_input_channels
    ):
        super().__init__()

        self.classifier = classifier
        self.expected_input_channels = int(expected_input_channels)

        self.register_buffer(
            "selected_channel_indices",
            torch.as_tensor(
                selected_channel_indices,
                dtype=torch.long
            )
        )

        self.register_buffer(
            "selected_adjacency",
            selected_adjacency.float()
        )

    def forward(self, full_x):
        if full_x.ndim != 4:
            raise ValueError(
                "Expected input shape [batch, time, channels, features]."
            )

        if full_x.shape[2] != self.expected_input_channels:
            raise ValueError(
                f"Expected {self.expected_input_channels} input channels, "
                f"but received {full_x.shape[2]}."
            )

        selected_x = full_x.index_select(
            dim=2,
            index=self.selected_channel_indices
        )

        return self.classifier(
            selected_x,
            self.selected_adjacency
        )


def load_cnt_with_training_alignment(cnt_path):
    """
    Load one CNT file using the same int32/int16 fallback and 40-channel
    alignment strategy used in the training-data loading cell.
    """
    if not os.path.exists(cnt_path):
        raise FileNotFoundError(f"CNT file not found:\n{cnt_path}")

    raw = None
    used_format = None

    for data_format in ["int32", "int16"]:
        try:
            raw = mne.io.read_raw_cnt(
                cnt_path,
                data_format=data_format,
                recompute_n_samples=True,
                preload=True,
                verbose=False
            )
            used_format = data_format
            break
        except Exception:
            continue

    if raw is None:
        raise RuntimeError(
            "Unable to load CNT file with either int32 or int16 format:\n"
            f"{cnt_path}"
        )

    # Align to the exact 40-channel template used before preprocessing.
    missing_channels = [
        channel
        for channel in MASTER_40_CHANNELS
        if channel not in raw.ch_names
    ]

    if missing_channels:
        zero_data = np.zeros(
            (len(missing_channels), raw.n_times),
            dtype=np.float64
        )

        missing_info = mne.create_info(
            ch_names=missing_channels,
            sfreq=raw.info["sfreq"],
            ch_types="eeg"
        )

        missing_raw = mne.io.RawArray(
            zero_data,
            missing_info,
            verbose=False
        )

        raw.add_channels(
            [missing_raw],
            force_update_info=True
        )

    raw.set_channel_types(
        {channel: "eeg" for channel in raw.ch_names}
    )

    raw.reorder_channels(MASTER_40_CHANNELS)

    return raw, used_format, missing_channels


def extract_single_sequence_for_deployment(
    clean_raw,
    channels,
    sequence_index=0
):
    """
    Reproduce one training-compatible sequence.

    Output shape:
        [1, SEQUENCE_LENGTH, 30 channels, 11 raw features]
    """
    if sequence_index < 0:
        raise ValueError("sequence_index must be non-negative.")

    missing_required_channels = [
        channel
        for channel in channels
        if channel not in clean_raw.ch_names
    ]

    if missing_required_channels:
        raise RuntimeError(
            "Preprocessed raw recording is missing required deployment "
            f"channels:\n{missing_required_channels}"
        )

    sfreq = clean_raw.info["sfreq"]
    data = clean_raw.get_data(picks=channels)

    window_size = int(round(WINDOW_SECONDS * sfreq))
    stride = int(round(window_size * (1.0 - WINDOW_OVERLAP)))

    if stride <= 0:
        raise RuntimeError(
            "WINDOW_OVERLAP creates a non-positive stride."
        )

    first_window_start = sequence_index * stride
    final_window_start = (
        first_window_start
        + (SEQUENCE_LENGTH - 1) * stride
    )

    final_window_end = final_window_start + window_size

    if final_window_end > data.shape[1]:
        raise IndexError(
            f"Sequence index {sequence_index} exceeds recording duration."
        )

    sequence_features = []

    for local_window_index in range(SEQUENCE_LENGTH):
        start = first_window_start + local_window_index * stride
        end = start + window_size

        window = data[:, start:end]

        if window.shape[1] != window_size:
            raise RuntimeError(
                "A demo window does not have the expected sample length."
            )

        # Uses the exact existing 11-feature extraction function from Cell 1.
        node_feature_matrix = extract_node_features(
            window=window,
            sfreq=sfreq,
            channels=channels
        )

        sequence_features.append(node_feature_matrix)

    sequence_features = np.asarray(
        sequence_features,
        dtype=np.float32
    )

    expected_shape = (
        SEQUENCE_LENGTH,
        len(channels),
        len(FEATURE_NAMES)
    )

    if tuple(sequence_features.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected extracted feature shape: {sequence_features.shape}. "
            f"Expected: {expected_shape}"
        )

    return torch.tensor(
        sequence_features,
        dtype=torch.float32
    ).unsqueeze(0)
