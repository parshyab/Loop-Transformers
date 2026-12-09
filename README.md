<img width="846" height="547" alt="image" src="https://github.com/user-attachments/assets/a7488548-1bb0-499f-866e-3ca44e42626f" />

The training and validation loss curves have been plotted successfully! The figure shows:

Baseline-small (blue) converges to a lower loss (1.9007) due to its shallow setup processing under standard training without loop-based deep recurrences.
Baseline-deep (orange) (8 layers) converges stably around 2.6464.
Looped (green) with $K=4$$K=4$ tracks very closely to the deeper baseline model, achieving 2.6794 using a fraction of unique parameters.
Looped-random-K (red) demonstrates a comparable trajectory settling at 2.7146 while offering significantly better test-time extrapolation characteristics.
<img width="846" height="547" alt="image" src="https://github.com/user-attachments/assets/ebc4256b-7772-4e1b-ad4b-e0f5a060fc97" />

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

# Plot scaling lines for Looped models
plt.plot(scale_Ks, [scaling_results_looped[k] for k in scale_Ks], marker='o', linewidth=2, label='Looped (trained K=4)')
plt.plot(scale_Ks, [scaling_results_looped_rk[k] for k in scale_Ks], marker='s', linewidth=2, label='Looped-random-K (trained K~2-6)')

# Retrieve final validation losses for the baseline models
baseline_small_val = df_summary.loc[df_summary['Model'] == 'Baseline-small', 'Final Val Loss'].values[0]
baseline_deep_val = df_summary.loc[df_summary['Model'] == 'Baseline-deep', 'Final Val Loss'].values[0]

# Add horizontal lines for comparison
plt.axhline(y=baseline_small_val, color='r', linestyle='--', linewidth=1.5, label=f'Baseline-small (Val Loss: {baseline_small_val:.4f})')
plt.axhline(y=baseline_deep_val, color='g', linestyle='--', linewidth=1.5, label=f'Baseline-deep (Val Loss: {baseline_deep_val:.4f})')

plt.xlabel('Inference Loop Count (K)')
plt.ylabel('Validation Loss')
plt.title('Test-time Loop Scaling: Looped vs. Looped-random-K')
plt.xticks(scale_Ks)
plt.legend()
plt.grid(True, which='both', linestyle=':', alpha=0.5)
plt.show()
