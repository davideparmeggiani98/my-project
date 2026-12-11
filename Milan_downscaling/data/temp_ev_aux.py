import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
from matplotlib import font_manager
import matplotlib.pyplot as plt

# Register the system DejaVu Sans font explicitly for cluster headless runs.
dejavu_font = '/usr/share/fonts/dejavu/DejaVuSans.ttf'
if os.path.exists(dejavu_font):
    font_manager.fontManager.addfont(dejavu_font)
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Helvetica', 'Arial', 'Liberation Sans']


def temp_ev_aux(times_all, AUX_VARS, X_high, OUTPUT_DIR):
    print("\n[DIAGNOSTIC] Temporal evolution of auxiliary features spatial variability")

    times_pd  = pd.DatetimeIndex(times_all)
    years_all = sorted(set(times_pd.year))

    # Auxiliary feature names derived from AUX_VARS (e.g. ['t2m'] or ['t2m', 'LST'])
    aux_channel_names = AUX_VARS
    n_aux = len(aux_channel_names)

    # Split boundaries — hardcoded to match train/val/test definition below
    val_start  = 2011
    test_start = 2014

    for aux_idx, aux_name in enumerate(aux_channel_names):
        ch = aux_idx + 1  # channel 0 is t2m
        print(f"\n  Processing auxiliary feature: '{aux_name}' (channel {ch})")

        if ch >= X_high.shape[-1]:
            print(f"    WARNING: X_high has only {X_high.shape[-1]} channel(s); "
                  f"no channel {ch} for '{aux_name}', skipping")
            continue

        aux_raw = X_high[..., ch]  # shape: (time, lat, lon)

        yearly_std        = []
        yearly_mean       = []
        yearly_valid_frac = []

        for year in years_all:
            year_mask = (times_pd.year == year) & (times_pd.month.isin([6, 7, 8]))
            aux_year  = aux_raw[year_mask]

            n_total = aux_year.size
            if n_total == 0:
                print(f"    WARNING: Year {year} has no JJA timesteps, skipping")
                yearly_std.append(np.nan)
                yearly_mean.append(np.nan)
                yearly_valid_frac.append(0.0)
                continue

            valid_mask = ~np.isnan(aux_year)
            n_valid    = int(np.sum(valid_mask))

            if n_valid > 0:
                valid_values = aux_year[valid_mask]
                yearly_std.append(float(np.std(valid_values)))
                yearly_mean.append(float(np.mean(valid_values)))
                yearly_valid_frac.append(n_valid / n_total)
            else:
                print(f"    WARNING: Year {year} has no valid pixels, skipping")
                yearly_std.append(np.nan)
                yearly_mean.append(np.nan)
                yearly_valid_frac.append(0.0)

            print(f"    {year}: std={yearly_std[-1]:.4f} | mean={yearly_mean[-1]:.4f} | "
                    f"valid={n_valid}/{n_total} ({n_valid/n_total*100:.1f}%)")

        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
        fig.suptitle(
            f"Temporal Evolution of Fine-Resolution '{aux_name}' (JJA) - Raw Data",
            fontsize=13, fontweight='bold'
        )

        axes[0].plot(years_all, yearly_std, marker='o', color='steelblue',
                        linewidth=2, label='Spatial Std')
        axes[0].set_ylim(0, 5)
        axes[0].axvspan(val_start,  test_start,        alpha=0.15, color='orange', label='Val period')
        axes[0].axvspan(test_start, years_all[-1] + 1, alpha=0.15, color='red',    label='Test period')
        axes[0].axvline(x=val_start,  color='orange', linestyle='--', linewidth=1.5)
        axes[0].axvline(x=test_start, color='red',    linestyle='--', linewidth=1.5,
                        label=f'Test start ({test_start})')
        axes[0].set_ylabel('Spatial Std\n(valid pixels only)', fontsize=11)
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)

        axes[1].plot(years_all, yearly_mean, marker='s', color='darkorange',
                        linewidth=2, label='Spatial Mean')
        axes[1].set_ylim(0, 350)
        axes[1].axvspan(val_start,  test_start,        alpha=0.15, color='orange')
        axes[1].axvspan(test_start, years_all[-1] + 1, alpha=0.15, color='red')
        axes[1].axvline(x=val_start,  color='orange', linestyle='--', linewidth=1.5)
        axes[1].axvline(x=test_start, color='red',    linestyle='--', linewidth=1.5)
        axes[1].set_ylabel('Spatial Mean\n(valid pixels only)', fontsize=11)
        axes[1].legend(fontsize=9)
        axes[1].grid(True, alpha=0.3)

        axes[2].bar(years_all, [f * 100 for f in yearly_valid_frac],
                    color='steelblue', alpha=0.6, label='Valid pixels %')
        axes[2].axvspan(val_start,  test_start,        alpha=0.15, color='orange')
        axes[2].axvspan(test_start, years_all[-1] + 1, alpha=0.15, color='red')
        axes[2].axvline(x=val_start,  color='orange', linestyle='--', linewidth=1.5)
        axes[2].axvline(x=test_start, color='red',    linestyle='--', linewidth=1.5)
        axes[2].set_ylabel('Valid Pixels (%)', fontsize=11)
        axes[2].set_xlabel('Year', fontsize=11)
        axes[2].set_ylim(0, 100)
        axes[2].legend(fontsize=9)
        axes[2].grid(True, alpha=0.3)

        plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.1, right=0.95, top=0.93, bottom=0.1)
        diag_path = os.path.join(OUTPUT_DIR, f'{aux_name}_fine_temporal_std_diagnostic.png')
        plt.savefig(diag_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n  Diagnostic plot saved to: {diag_path}")

    print("\n[DIAGNOSTIC SUMMARY]")
    print("  -> Std drops sharply at split boundary : distributional shift (sensor/product change)")
    print("  -> Std drops WITH valid pixel fraction : masking artefact, not a real shift")
    print("  -> Std stable across all years         : feature is consistent, investigate model\n")
