"""Build a summary bar plot of ArcFace similarity by config."""
import csv
import matplotlib.pyplot as plt
import numpy as np

CONFIGS = [
    ('01_base',        'base Flux',           '#999999'),
    ('02_lora',        '+ LoRA',              '#2e7d32'),
    ('03_lora_pulid',  '+ LoRA + PuLID',      '#1565c0'),
    ('04_full',        '+ LoRA + PuLID + CN', '#c62828'),
]

def load(csv_path):
    sims = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            try:
                sims.append(float(r['sim']))
            except Exception:
                pass
    return np.array(sims)

def main():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    means, medians, stds, labels, colors = [], [], [], [], []
    for cfg, label, color in CONFIGS:
        sims = load(f'/root/avatar/eval/{cfg}.csv')
        means.append(sims.mean())
        medians.append(np.median(sims))
        stds.append(sims.std())
        labels.append(label)
        colors.append(color)

    # Bar plot mean with error bars
    ax = axes[0]
    x = np.arange(len(labels))
    bars = ax.bar(x, means, color=colors, edgecolor='black', linewidth=1.5)
    ax.errorbar(x, means, yerr=stds, fmt='none', color='black', capsize=5, elinewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.set_ylabel('ArcFace cosine similarity\n(vs reference centroid)', fontsize=11)
    ax.set_title('Identity similarity by configuration\n(higher = closer to reference)', fontsize=12)
    ax.axhline(0.3, color='gray', linestyle='--', linewidth=1, label='"same person" threshold')
    ax.axhline(0, color='black', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(-0.1, 1.0)
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.annotate(f'{m:.3f}\n±{s:.3f}', xy=(i, m), xytext=(0, 10),
                    textcoords='offset points', ha='center', fontsize=9, fontweight='bold')
    ax.legend(loc='upper left')

    # Box plot distribution
    ax = axes[1]
    data = [load(f'/root/avatar/eval/{cfg}.csv') for cfg, _, _ in CONFIGS]
    bp = ax.boxplot(data, labels=labels, patch_artist=True, widths=0.6, showmeans=True,
                    meanprops={'marker': 'D', 'markerfacecolor': 'white', 'markeredgecolor': 'black'})
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.set_ylabel('ArcFace cosine similarity', fontsize=11)
    ax.set_title('Per-image distribution\n(each dot = one generated image)', fontsize=12)
    ax.axhline(0.3, color='gray', linestyle='--', linewidth=1)
    ax.grid(axis='y', alpha=0.3)
    ax.set_xticklabels(labels, rotation=15, ha='right')
    # jitter points
    for i, d in enumerate(data):
        x_jitter = np.random.normal(i+1, 0.04, size=len(d))
        ax.scatter(x_jitter, d, color='black', alpha=0.5, s=25, zorder=3)
    ax.set_ylim(-0.1, 1.0)

    plt.suptitle('Flux character consistency pipeline: ablation across 9 prompts', fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('/root/avatar/gallery/summary_plot.png', dpi=120, bbox_inches='tight')
    print('saved summary_plot.png')

if __name__ == '__main__':
    main()
