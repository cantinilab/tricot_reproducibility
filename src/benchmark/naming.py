from __future__ import annotations

import re

CAD_WEEKS = (0, 3, 5, 7, 9, 12, 16)

def display_transition_label(dataset_name: str, index: int) -> str:
    """Return the paper label for one consecutive real-data transition."""
    if dataset_name == "CADstanford":
        return f"W{CAD_WEEKS[index]}-W{CAD_WEEKS[index + 1]}"
    if dataset_name.startswith("BCellDonor"):
        return f"D{index}-D{index + 1}"
    return f"tp{index}"


def normalize_transition_label(label: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z._-]+", "_", str(label)).strip("_")
    return cleaned or "transition"


def infer_consecutive_transition_labels(dataset, n_matrices: int, obs_key: str = "time") -> list[str] | None:
    if n_matrices <= 1:
        return None

    ordered = sorted(dataset.get_adata().obs[obs_key].unique().tolist())
    if len(ordered) - 1 != n_matrices:
        return None

    return [f"{a}_to_{b}" for a, b in zip(ordered[:-1], ordered[1:])]
