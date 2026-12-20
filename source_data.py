"""Export Source Data for Figs 1-6 directly from the plotted matplotlib artists.

Provides the generic matplotlib artist extractor `extract(fig, fign)` used by `source_data_rev.py`
to write every plotted element (lines, error bars, scatter points, bars, heat-map cells) to
Source_Data_FigN.csv in long format, one row per plotted value.
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib.lines import Line2D
from matplotlib.collections import PathCollection, LineCollection, PolyCollection
from matplotlib.patches import Rectangle
from matplotlib.image import AxesImage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figs  # noqa: E402


def panel_letter(ax, letter, **kw):
    ax._panel_letter = letter
    ax.text(-0.1, 1.05, letter, transform=ax.transAxes, fontweight='bold')


def _ticks(axis):
    locs = axis.get_majorticklocs()
    labs = [t.get_text() for t in axis.get_majorticklabels()]
    if not any(labs) or len(locs) != len(labs):
        return None
    try:
        [float(l.replace('−', '-')) for l in labs if l]
        return None  # numeric axis
    except ValueError:
        return list(zip(locs, labs))


def _cat(ticks, v):
    if ticks is None or v is None or not np.isfinite(v):
        return ''
    d = [abs(v - l) for l, _ in ticks]
    k = int(np.argmin(d))
    return ticks[k][1] if d[k] < 0.5 else ''


def extract(fig, fign):
    rows = []
    last_panel, last_title = '', ''
    for ax in fig.axes:
        panel = getattr(ax, '_panel_letter', '')
        if ax.get_label() == '<colorbar>':
            continue
        if panel:
            last_panel, last_title = panel, ax.get_title(loc='left') or ax.get_title()
        subplot = ' / '.join(t.get_text() for t in ax.texts
                             if t.get_text() != panel and t.get_transform() == ax.transAxes)
        if not panel:
            panel = last_panel
        title = ax.get_title(loc='left') or ax.get_title() or last_title
        xl, yl = ax.get_xlabel(), ax.get_ylabel()
        tx, ty = _ticks(ax.xaxis), _ticks(ax.yaxis)
        base = dict(figure=f'Fig. {fign}', panel=panel, panel_title=title, subplot=subplot, x_axis=xl, y_axis=yl)

        def add(kind, series, x, y, **extra):
            r = dict(base, element=kind, series=series, x=x, y=y,
                     x_category=_cat(tx, x), y_category=_cat(ty, y))
            r.update(extra)
            rows.append(r)

        for ln in ax.get_lines():
            x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
            lab = ln.get_label()
            if len(x) == 2 and lab.startswith('_') and (np.allclose(x, [0, 1]) or np.allclose(y, [0, 1])) and ln.get_transform() != ax.transData:
                continue
            sty = f"{matplotlib.colors.to_hex(ln.get_color())} {ln.get_linestyle()} {ln.get_marker()}"
            for xi, yi in zip(x, y):
                add('line/marker', '' if lab.startswith('_') else lab, xi, yi, style=sty)
        for coll in ax.collections:
            lab = coll.get_label()
            lab = '' if lab.startswith('_') else lab
            if isinstance(coll, PathCollection):
                off = coll.get_offsets(); sz = coll.get_sizes()
                fc = coll.get_facecolors()
                sty = matplotlib.colors.to_hex(fc[0]) if len(fc) else ''
                for i, (xi, yi) in enumerate(np.asarray(off)):
                    add('scatter', lab, xi, yi, marker_area=float(sz[i % len(sz)]) if len(sz) else np.nan, style=sty)
            elif isinstance(coll, LineCollection):
                for seg in coll.get_segments():
                    seg = np.asarray(seg)
                    if len(seg) == 2:
                        add('interval', lab, seg[0, 0], seg[0, 1], x_end=seg[1, 0], y_end=seg[1, 1])
            elif isinstance(coll, PolyCollection):
                for p in coll.get_paths():
                    v = p.vertices
                    for xi, yi in v[:-1]:
                        add('band vertex (outline of shaded interval)', lab, float(xi), float(yi))
        for p in ax.patches:
            if isinstance(p, Rectangle) and p.get_width() != 0 and p.get_height() != 0:
                lab = p.get_label()
                x0, y0, w, h = p.get_x(), p.get_y(), p.get_width(), p.get_height()
                horiz = ty is not None and tx is None
                if horiz:
                    add('bar', '' if lab.startswith('_') else lab, x0 + w, y0 + h / 2, bar_start=x0)
                else:
                    add('bar', '' if lab.startswith('_') else lab, x0 + w / 2, y0 + h, bar_start=y0)
        for im in ax.images:
            if isinstance(im, AxesImage):
                A = np.ma.filled(np.asarray(im.get_array(), float), np.nan)
                for i in range(A.shape[0]):
                    for j in range(A.shape[1]):
                        add('heatmap cell', 'cell value', j, i, value=A[i, j])
    return pd.DataFrame(rows)


def main(outdir):
    os.makedirs(outdir, exist_ok=True)
    R = figs.load()
    out = {}
    for n in range(1, 7):
        fig = getattr(figs, f'fig{n}')(R, panel_letter)
        df = extract(fig, n)
        fn = os.path.join(outdir, f'Source_Data_Fig{n}.csv')
        df.to_csv(fn, index=False, encoding='utf-8-sig')
        out[fn] = (len(df), sorted(set(df['panel'])))
        matplotlib.pyplot.close(fig)
    # Underlying tables for panels whose plotted x positions include display offsets
    extra = {'Source_Data_Fig3_onestep_table.csv': figs.onestep_eval(R['os']),
             'Source_Data_Fig3_synthetic_table.csv': figs.synth_onestep(R),
             'Source_Data_Fig4a_lopo_table.csv': figs.lopo_table(R)}
    for fn, t in extra.items():
        if isinstance(t, tuple):
            t = t[0]
        t = pd.DataFrame(t)
        t = t[[c for c in t.columns if not isinstance(t[c].iloc[0], (list, np.ndarray))]]
        t.to_csv(os.path.join(outdir, fn), index=False, encoding='utf-8-sig')
        out[fn] = (len(t), list(t.columns)[:8])
    return out


if __name__ == '__main__':
    for k, v in main(sys.argv[1] if len(sys.argv) > 1 else 'source_data').items():
        print(k, v)
