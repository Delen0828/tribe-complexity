"""Nilearn cortical rendering for the lab."""
import os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1] / 'run/tribe'
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'cache/matplotlib'))


def brain(fig, cell, fs, values, hemi, view, limit, positive=False, *, color_range=None):
    from nilearn import plotting
    from nilearn.surface import PolyMesh, load_surf_data
    ax = fig.add_subplot(cell, projection='3d')
    if hemi == 'both':
        # PolyMesh keeps the inflated hemispheres side by side and preserves
        # the model's left-then-right vertex order in one inferior projection.
        mesh = PolyMesh(left=fs['infl_left'], right=fs['infl_right'])
        half = values
        background = np.concatenate([load_surf_data(fs[f'sulc_{h}'])
                                     for h in ('left', 'right')])
    else:
        mesh = fs[f'infl_{hemi}']
        half = values[:10242] if hemi == 'left' else values[10242:]
        background = fs[f'sulc_{hemi}']
    if color_range is None:
        vmin, vmax = (0 if positive else -limit), limit
        cmap = 'hot' if positive else 'RdBu_r'
    else:
        vmin, vmax = color_range
        cmap = 'viridis'
    plotting.plot_surf_stat_map(
        mesh, half, hemi=hemi, view=view,
        bg_map=background, cmap=cmap, vmin=vmin, vmax=vmax,
        symmetric_cbar=color_range is None and not positive, colorbar=False, axes=ax, figure=fig,
        threshold=1e-12 if positive else None,
    )
    if hemi == 'both' and view == 'ventral':
        # Keep anterior at the top, with hemispheres side by side. Looking
        # from below puts anatomical right on the left of the image.
        ax.view_init(elev=-90, azim=90)
        for x, label in ((.26, 'R'), (.74, 'L')):
            ax.text2D(x, .04, label, transform=ax.transAxes, ha='center', fontsize=8)
    title = 'Inferior / ventral · both hemispheres' if hemi == 'both' else f'{hemi.capitalize()} {view}'
    ax.set_title(title, fontsize=8 if hemi == 'both' else 10, pad=0)
    return ax

