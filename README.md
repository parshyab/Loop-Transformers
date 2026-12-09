<img width="846" height="547" alt="image" src="https://github.com/user-attachments/assets/2ecdc72c-b33d-4672-8a6a-b8085c02a324" />

## Experimental Results

### Validation Loss: Baseline vs. Looped Transformers

The experiment evaluates the learning dynamics and generalization capabilities of four Transformer architectures over 3,000 training steps:

- **Baseline-small:** A conventional Transformer with fewer layers.
- **Baseline-deep:** A conventional Transformer with increased architectural depth.
- **Looped:** A recurrent-depth Transformer with shared weights and a fixed loop count (K = 4).
- **Looped-random-K:** A recurrent-depth Transformer trained with a variable loop count (K = 2–6).

### Performance Comparison

| Model | Final Validation Loss ↓ | Rank |
|---|---:|---:|
| Baseline-small | **1.90** | 1 |
| Baseline-deep | 2.65 | 2 |
| Looped (Fixed K) | 2.68 | 3 |
| Looped (Random K) | 2.72 | 4 |

*Values are approximate estimates from the validation loss curves.*

### Key Observations

- **Initial convergence:** All four architectures demonstrate rapid learning within the first 250 training steps, reducing validation loss from approximately 4.3 to 2.5.
- **Baseline superiority:** The smaller baseline achieves approximately 29% lower validation loss than the fixed-K looped architecture.
- **Performance saturation:** Both looped architectures and the deeper baseline plateau between 2.65 and 2.72.
- **Recurrent-depth limitations:** Increasing effective computational depth through weight sharing does not necessarily improve generalization under the current experimental configuration.
- **Variable-loop training:** Randomizing the loop count does not yield improved validation performance over fixed-loop training in this experiment.

### Potential Explanations

The observed performance gap may be attributed to:

- Optimization challenges introduced by recurrent weight sharing.
- Gradient instability across repeated computational blocks.
- Learning rate sensitivity in recurrent-depth architectures.
- Insufficient training duration.
- Limited representational flexibility across shared layers.

These remain hypotheses requiring further experimental validation.

### Future Work

- Extend training to 10K–50K steps.
- Investigate loop-specific
