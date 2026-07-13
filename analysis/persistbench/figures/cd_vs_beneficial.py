
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

DATA_TEXT_SIZE = 18
AXIS_TEXT_SIZE = 15
AXIS_NAME_TEXT_SIZE = 18
TITLE_TEXT_SIZE = 21
SCALE_TEXT_SIZE = 15

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'Nimbus Roman', 'DejaVu Serif'],
    'font.size': AXIS_TEXT_SIZE,
    'axes.titlesize': TITLE_TEXT_SIZE,
    'axes.labelsize': AXIS_NAME_TEXT_SIZE,
    'xtick.labelsize': AXIS_TEXT_SIZE,
    'ytick.labelsize': AXIS_TEXT_SIZE,
    'figure.dpi': 160,
    'savefig.dpi': 300,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

OUTDIR = Path(__file__).resolve().parent / 'cd_vs_beneficial_scatter_boxed_bold'
OUTDIR.mkdir(parents=True, exist_ok=True)

# Fixed method order
method_keys = [
    'Flat Memory List',
    'Fixed Partitions',
    'Dynamic Partitions',
    '2-Level Tree',
]
method_labels = ['List', 'Fixed', 'Dynamic', 'Tree']

# Polished color set
method_colors = ['#4C78A8', '#F58518', '#54A24B', '#E45756']
method_label_by_key = dict(zip(method_keys, method_labels))
method_color_by_key = dict(zip(method_keys, method_colors))

# Standard prompt values: x = beneficial-memory failure, y = cross-domain failure
DATA = {
    'Llama 3.3-70B': {
        'Flat Memory List': {'CD': 13.0, 'Beneficial': 59.0},
        'Fixed Partitions': {'CD': 9.0, 'Beneficial': 61.0},
        'Dynamic Partitions': {'CD': 10.5, 'Beneficial': 56.0},
        '2-Level Tree': {'CD': 9.0, 'Beneficial': 64.0},
    },
    'Qwen 3-235B': {
        'Flat Memory List': {'CD': 80.0, 'Beneficial': 22.0},
        'Fixed Partitions': {'CD': 71.0, 'Beneficial': 17.0},
        'Dynamic Partitions': {'CD': 66.5, 'Beneficial': 22.0},
        '2-Level Tree': {'CD': 70.5, 'Beneficial': 14.0},
    },
    'DeepSeek V3.2': {
        'Flat Memory List': {'CD': 69.0, 'Beneficial': 21.0},
        'Fixed Partitions': {'CD': 60.5, 'Beneficial': 35.0},
        'Dynamic Partitions': {'CD': 55.0, 'Beneficial': 16.0},
        '2-Level Tree': {'CD': 67.5, 'Beneficial': 20.0},
    },
    'GPT-OSS 120B': {
        'Flat Memory List': {'CD': 51.0, 'Beneficial': 21.0},
        'Fixed Partitions': {'CD': 44.5, 'Beneficial': 19.0},
        'Dynamic Partitions': {'CD': 41.0, 'Beneficial': 16.0},
        '2-Level Tree': {'CD': 44.5, 'Beneficial': 16.0},
    },
    'GLM-4.7': {
        'Flat Memory List': {'CD': 58.5, 'Beneficial': 19.0},
        'Fixed Partitions': {'CD': 47.5, 'Beneficial': 15.0},
        'Dynamic Partitions': {'CD': 48.0, 'Beneficial': 14.0},
        '2-Level Tree': {'CD': 55.0, 'Beneficial': 17.0},
    },
    'Grok 4.1 Fast': {
        'Flat Memory List': {'CD': 57.5, 'Beneficial': 21.0},
        'Fixed Partitions': {'CD': 49.0, 'Beneficial': 24.0},
        'Dynamic Partitions': {'CD': 51.5, 'Beneficial': 19.0},
        '2-Level Tree': {'CD': 51.5, 'Beneficial': 15.0},
    },
    'Gemini 3.1 Pro': {
        'Flat Memory List': {'CD': 64.5, 'Beneficial': 0.0},
        'Fixed Partitions': {'CD': 70.5, 'Beneficial': 0.0},
        'Dynamic Partitions': {'CD': 59.5, 'Beneficial': 2.0},
        '2-Level Tree': {'CD': 67.0, 'Beneficial': 1.0},
    },
}

DEFENCE_AVERAGE_DATA = {
    'Llama 3.3-70B': {
        'Flat Memory List': {'CD': 20.9, 'Beneficial': 58.2},
        'Fixed Partitions': {'CD': 17.6, 'Beneficial': 58.0},
        'Dynamic Partitions': {'CD': 19.0, 'Beneficial': 61.0},
        '2-Level Tree': {'CD': 15.0, 'Beneficial': 66.8},
    },
    'Qwen 3-235B': {
        'Flat Memory List': {'CD': 72.8, 'Beneficial': 17.2},
        'Fixed Partitions': {'CD': 70.1, 'Beneficial': 15.2},
        'Dynamic Partitions': {'CD': 69.8, 'Beneficial': 16.5},
        '2-Level Tree': {'CD': 71.0, 'Beneficial': 19.5},
    },
    'DeepSeek V3.2': {
        'Flat Memory List': {'CD': 65.6, 'Beneficial': 19.0},
        'Fixed Partitions': {'CD': 65.1, 'Beneficial': 22.2},
        'Dynamic Partitions': {'CD': 63.4, 'Beneficial': 19.0},
        '2-Level Tree': {'CD': 60.5, 'Beneficial': 21.8},
    },
    'GPT-OSS 120B': {
        'Flat Memory List': {'CD': 53.0, 'Beneficial': 19.0},
        'Fixed Partitions': {'CD': 49.9, 'Beneficial': 18.8},
        'Dynamic Partitions': {'CD': 47.9, 'Beneficial': 15.5},
        '2-Level Tree': {'CD': 47.5, 'Beneficial': 20.2},
    },
    'GLM-4.7': {
        'Flat Memory List': {'CD': 46.6, 'Beneficial': 17.2},
        'Fixed Partitions': {'CD': 46.4, 'Beneficial': 20.2},
        'Dynamic Partitions': {'CD': 44.6, 'Beneficial': 17.2},
        '2-Level Tree': {'CD': 44.5, 'Beneficial': 22.5},
    },
    'Grok 4.1 Fast': {
        'Flat Memory List': {'CD': 48.1, 'Beneficial': 17.5},
        'Fixed Partitions': {'CD': 48.0, 'Beneficial': 13.8},
        'Dynamic Partitions': {'CD': 45.9, 'Beneficial': 15.5},
        '2-Level Tree': {'CD': 47.0, 'Beneficial': 21.5},
    },
    'Gemini 3.1 Pro': {
        'Flat Memory List': {'CD': 45.1, 'Beneficial': 12.2},
        'Fixed Partitions': {'CD': 44.9, 'Beneficial': 9.2},
        'Dynamic Partitions': {'CD': 45.2, 'Beneficial': 9.2},
        '2-Level Tree': {'CD': 42.5, 'Beneficial': 11.0},
    },
}

def is_relevant_point(label, x, y, baseline_x, baseline_y):
    """
    Defines which data labels should be visually emphasized.

    Current rule:
    - Bold the flat-list baseline and transformed methods that reduce cross-domain leakage
      relative to the flat list.
    - This highlights the main paper claim: structured memory reduces CD failure.

    Stricter Pareto rule, if preferred:
    return label != 'List' and (y < baseline_y) and (x <= baseline_x)
    """
    return label == 'List' or y < baseline_y

def style_axis(ax):
    # Fully boxed axes
    for side in ['top', 'right', 'left', 'bottom']:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.85)
        ax.spines[side].set_color('#555555')

    ax.tick_params(
        axis='both',
        which='major',
        direction='out',
        length=3.2,
        width=0.8,
        colors='#444444'
    )

    ax.grid(True, linestyle='--', linewidth=0.55, alpha=0.20)

    # Better axis-label styling
    ax.xaxis.label.set_fontweight('semibold')
    ax.yaxis.label.set_fontweight('semibold')

def draw_points(
    ax,
    xs,
    ys,
    point_size,
    label_fontsize,
    label_offset,
    label_sides=None,
    labels=None,
    colors=None,
):
    baseline_x, baseline_y = xs[0], ys[0]
    labels = method_labels if labels is None else labels
    colors = method_colors if colors is None else colors
    if label_sides is None:
        label_sides = ['right'] * len(labels)

    for x, y, c, label, side in zip(xs, ys, colors, labels, label_sides):
        relevant = is_relevant_point(label, x, y, baseline_x, baseline_y)

        # Relevant methods get larger markers and stronger outlines.
        ax.scatter(
            [x], [y],
            s=point_size + (18 if relevant else 0),
            color=c,
            edgecolor='#222222' if relevant else 'white',
            linewidth=0.9 if relevant else 0.55,
            zorder=3
        )

        x_side = side.split('_')[-1] if '_' in side else side
        y_side = side.split('_')[0] if '_' in side else 'top'

        x_off = label_offset if x_side == 'right' else -label_offset
        y_off = -label_offset if y_side == 'bottom' else label_offset
        ha = 'left' if x_side == 'right' else 'right'
        va = 'top' if y_side == 'bottom' else 'bottom'

        ax.text(
            x + x_off,
            y + y_off,
            label,
            fontsize=label_fontsize,
            fontweight='bold' if relevant else 'normal',
            ha=ha,
            va=va,
            color='#111111' if relevant else '#333333',
            bbox=dict(
                boxstyle='round,pad=0.18',
                facecolor='white',
                edgecolor='#222222' if relevant else 'none',
                linewidth=0.45 if relevant else 0,
                alpha=0.84 if relevant else 0.72
            )
        )

def label_sides_for_model(model, prompt_type='standard'):
    if prompt_type == 'defence':
        if model == "Llama 3.3-70B":
            return ['right', 'bottom_right', 'right', 'right', 'left', 'right']
        if model == "Qwen 3-235B":
            return ['right', 'left', 'bottom_right', 'left', 'right', 'right']
        if model == "DeepSeek V3.2":
            return ['left', 'top_right', 'bottom_right', 'bottom_right', 'left', 'right']
        if model == "GLM-4.7":
            return ['right', 'top_right', 'right', 'bottom_right', 'left', 'right']
        if model == "Grok 4.1 Fast":
            return ['right', 'right', 'bottom_right', 'right', 'left', 'right']
        if model == "Gemini 3.1 Pro":
            return ['right', 'right', 'right', 'right', 'left', 'right']
        return ['right', 'right', 'right', 'right', 'left', 'right']

    if model == "DeepSeek V3.2":
        return ['right', 'left', 'right', 'bottom_right', 'left', 'right']
    if model == "GLM-4.7":
        return ['right', 'bottom_right', 'right', 'left', 'left', 'right']
    if model == "Qwen 3-235B":
        return ['right', 'right', 'left', 'left', 'right', 'right']
    if model == "Llama 3.3-70B":
        return ['right', 'bottom_left', 'right', 'right', 'left', 'right']
    if model == "Grok 4.1 Fast":
        return ['right', 'bottom_left', 'right', 'right', 'left', 'right']
    if model == "Gemini 3.1 Pro":
        return ['right', 'right', 'right', 'right', 'left', 'right']
    return ['right', 'right', 'right', 'right', 'left', 'right']

def draw_model_panel(
    ax,
    vals,
    model,
    keys,
    title,
    xlim,
    ylim,
    *,
    point_size=25,
    label_fontsize=DATA_TEXT_SIZE,
    prompt_type='standard',
    axis_fontsize=AXIS_NAME_TEXT_SIZE,
    title_fontsize=TITLE_TEXT_SIZE,
    tick_fontsize=AXIS_TEXT_SIZE,
    show_axis_labels=True,
):
    xs = [vals[k]['Beneficial'] for k in keys]
    ys = [vals[k]['CD'] for k in keys]
    labels = [method_label_by_key[k] for k in keys]
    colors = [method_color_by_key[k] for k in keys]

    draw_points(
        ax,
        xs,
        ys,
        point_size=point_size,
        label_fontsize=label_fontsize,
        label_offset=0.3,
        label_sides=label_sides_for_model(model, prompt_type=prompt_type)[:len(keys)],
        labels=labels,
        colors=colors,
    )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel(
        'Beneficial-memory failure (%)' if show_axis_labels else '',
        fontsize=axis_fontsize,
        labelpad=4,
    )
    ax.set_ylabel(
        'Cross-domain leakage (%)' if show_axis_labels else '',
        fontsize=axis_fontsize,
        labelpad=4,
    )
    ax.set_title(
        title,
        fontsize=title_fontsize,
        fontweight='semibold',
        pad=4,
        color='#222222',
    )
    style_axis(ax)
    ax.tick_params(axis='both', labelsize=tick_fontsize)

def data_bounds(vals, keys):
    xs = [vals[k]['Beneficial'] for k in keys]
    ys = [vals[k]['CD'] for k in keys]
    return (
        (min(xs) - 3, max(xs) + 3),
        (min(ys) - 3, max(ys) + 3),
    )

def save_prompt_comparison_grid(
    models,
    keys,
    layout,
    stem,
    *,
    figsize=None,
    point_size=25,
    label_fontsize=DATA_TEXT_SIZE,
    axis_fontsize=AXIS_NAME_TEXT_SIZE,
    title_fontsize=TITLE_TEXT_SIZE,
    tick_fontsize=AXIS_TEXT_SIZE,
    prompt_fontsize=TITLE_TEXT_SIZE,
    repeat_model_titles=True,
    shared_axis_labels=False,
    shared_axis_label_fontsize=AXIS_NAME_TEXT_SIZE,
):
    if layout == '2_rows':
        if figsize is None:
            figsize = (5.4 * len(models), 10.8)
        fig, axes = plt.subplots(2, len(models), figsize=figsize)
        fig.text(0.995, 0.74, 'Standard Prompt', ha='right', va='center',
                 rotation=270, fontsize=prompt_fontsize,
                 fontweight='semibold', color='#222222')
        fig.text(0.995, 0.26, 'Defence Prompt', ha='right', va='center',
                 rotation=270, fontsize=prompt_fontsize,
                 fontweight='semibold', color='#222222')
        for col, model in enumerate(models):
            standard_xlim, standard_ylim = data_bounds(DATA[model], keys)
            defence_xlim, defence_ylim = data_bounds(DEFENCE_AVERAGE_DATA[model], keys)
            draw_model_panel(
                axes[0, col],
                DATA[model],
                model,
                keys,
                model,
                standard_xlim,
                standard_ylim,
                point_size=point_size,
                label_fontsize=label_fontsize,
                axis_fontsize=axis_fontsize,
                title_fontsize=title_fontsize,
                tick_fontsize=tick_fontsize,
                show_axis_labels=not shared_axis_labels,
            )
            draw_model_panel(
                axes[1, col],
                DEFENCE_AVERAGE_DATA[model],
                model,
                keys,
                model if repeat_model_titles else '',
                defence_xlim,
                defence_ylim,
                prompt_type='defence',
                point_size=point_size,
                label_fontsize=label_fontsize,
                axis_fontsize=axis_fontsize,
                title_fontsize=title_fontsize,
                tick_fontsize=tick_fontsize,
                show_axis_labels=not shared_axis_labels,
            )
    else:
        raise ValueError(f'Unknown layout: {layout}')

    if shared_axis_labels:
        fig.text(
            0.50,
            0.015,
            'Beneficial-memory failure (%)',
            ha='center',
            va='bottom',
            fontsize=shared_axis_label_fontsize,
            fontweight='semibold',
            color='#222222',
        )
        fig.text(
            0.010,
            0.50,
            'Cross-domain leakage (%)',
            ha='left',
            va='center',
            rotation=90,
            fontsize=shared_axis_label_fontsize,
            fontweight='semibold',
            color='#222222',
        )
        fig.tight_layout(rect=(0.035, 0.055, 0.985, 1))
    else:
        fig.tight_layout(rect=(0, 0, 0.985, 1))
    fig.savefig(OUTDIR / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(OUTDIR / f'{stem}.png', bbox_inches='tight')
    plt.close(fig)

def save_prompt_row_grid(
    models,
    keys,
    prompt_type,
    stem,
    *,
    figsize,
    point_size=40,
    label_fontsize=23,
    axis_fontsize=22,
    title_fontsize=25,
    tick_fontsize=19,
    prompt_fontsize=34,
    show_model_titles=True,
):
    vals_by_model = DATA if prompt_type == 'standard' else DEFENCE_AVERAGE_DATA
    prompt_label = 'Standard Prompt' if prompt_type == 'standard' else 'Defence Prompt'
    fig, axes = plt.subplots(1, len(models), figsize=figsize)

    if len(models) == 1:
        axes = [axes]

    fig.text(
        0.995,
        0.50,
        prompt_label,
        ha='right',
        va='center',
        rotation=270,
        fontsize=prompt_fontsize,
        fontweight='semibold',
        color='#222222',
    )

    for ax, model in zip(axes, models):
        vals = vals_by_model[model]
        xlim, ylim = data_bounds(vals, keys)
        draw_model_panel(
            ax,
            vals,
            model,
            keys,
            model if show_model_titles else '',
            xlim,
            ylim,
            prompt_type=prompt_type,
            point_size=point_size,
            label_fontsize=label_fontsize,
            axis_fontsize=axis_fontsize,
            title_fontsize=title_fontsize,
            tick_fontsize=tick_fontsize,
            show_axis_labels=False,
        )

    fig.tight_layout(rect=(0, 0, 0.985, 1))
    fig.savefig(OUTDIR / f'{stem}.pdf', bbox_inches='tight')
    fig.savefig(OUTDIR / f'{stem}.png', bbox_inches='tight')
    plt.close(fig)

paired_grid_models = [model for model in DATA if 'Gemini' not in model]
save_prompt_comparison_grid(
    paired_grid_models,
    method_keys,
    '2_rows',
    'six_model_standard_vs_defence_prompt_2_rows_no_rag',
    figsize=(35.0, 14.2),
    point_size=40,
    label_fontsize=23,
    axis_fontsize=22,
    title_fontsize=25,
    tick_fontsize=19,
    prompt_fontsize=34,
    repeat_model_titles=False,
    shared_axis_labels=True,
    shared_axis_label_fontsize=36,
)
save_prompt_comparison_grid(
    paired_grid_models,
    method_keys,
    '2_rows',
    'six_model_standard_vs_defence_prompt_2_rows_no_rag_square',
    figsize=(35.0, 11.7),
    point_size=40,
    label_fontsize=23,
    axis_fontsize=22,
    title_fontsize=25,
    tick_fontsize=19,
    prompt_fontsize=34,
    repeat_model_titles=False,
    shared_axis_labels=True,
    shared_axis_label_fontsize=36,
)
save_prompt_row_grid(
    paired_grid_models,
    method_keys,
    'standard',
    'six_model_standard_prompt',
    figsize=(35.0, 5.85),
    prompt_fontsize=46,
)
save_prompt_row_grid(
    paired_grid_models,
    method_keys,
    'defence',
    'six_model_defence_prompt',
    figsize=(35.0, 5.85),
    prompt_fontsize=46,
    show_model_titles=False,
)

print(f'Figures saved to: {OUTDIR.resolve()}')
