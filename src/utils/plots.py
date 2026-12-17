import matplotlib.pyplot as plt
import numpy as np

from matplotlib.colors import TwoSlopeNorm


def plot_signed_matrix(signed_predicted, title, path, figsize=(6, 5), dpi=180):
    fig, ax = plt.subplots(figsize=figsize)

    abs_max = np.abs(signed_predicted).max()
    if abs_max == 0:
        abs_max = 1.0
    norm_ = TwoSlopeNorm(vmin=-abs_max, vcenter=0, vmax=abs_max)
    im = ax.imshow(signed_predicted, cmap="coolwarm", norm=norm_)

    plt.colorbar(im, ax=ax)
    plt.title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close()
