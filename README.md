<img width="846" height="547" alt="image" src="https://github.com/user-attachments/assets/2ecdc72c-b33d-4672-8a6a-b8085c02a324" />
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
for name, hist in histories.items():
    steps = [h[0] for h in hist]
    val_losses = [h[2] for h in hist]
    plt.plot(steps, val_losses, marker='o', label=f'{name} (Val Loss)')

plt.xlabel('Training Steps')
plt.ylabel('Validation Loss')
plt.title('Validation Loss Curves of Baseline vs. Looped Models')
plt.legend()
plt.grid(True)
plt.show()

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
