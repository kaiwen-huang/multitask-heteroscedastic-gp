# Multitask Heteroscedastic Gaussian Process (MHGP)

A Bayesian machine learning framework for treatment effect estimation with heteroscedastic uncertainty quantification.

## Project Structure

```
├── data/                          # Data storage
│   ├── results/                   # Experimental results organized by exp_id
│   ├── synthetic/                 # Synthetic experimental data organized by exp_id
│   └── exp_list.txt              # Experiment registry
│
├── docs/                          # Documentation and analysis
│   ├── notebooks/
│   │   ├── benchmark/            # Single-run benchmarks (RandomForest, CausalForest)
│   │   └── final/                # Presentation-ready experiments
│   ├── plots/                    # Generated PNG visualizations
│   └── ppt/                      # Presentation materials
│
├── src/                           # Source code
│   ├── data/
│   │   ├── allocate.py           # Scorer: Evaluation metrics and result allocation
│   │   ├── experiment.py         # Configuration management and experiment setup
│   │   └── synthetic.py          # Synthetic data generation pipeline
│   │
│   ├── models/
│   │   ├── forest.py             # RandomForest and CausalForest implementations
│   │   ├── gp.py                 # MHGP model core implementation
│   │   ├── kernel.py             # Multitask kernels (SeperateIndependent, LinearCoregionalization)
│   │   └── likelihood.py         # SwitchedLikelihood and WeightedElboSVGP
│   │
│   ├── results/
│   │   ├── plot.py               # Basic plotting utilities
│   │   ├── plot_record_detail.py # Detailed result visualization
│   │   └── process.py            # Post-experiment result aggregation
│   │
│   └── utils/
│       ├── functions.py          # Mathematical utility functions
│       ├── normal.py             # Normal distribution utilities
│       └── util.py               # General helper functions
│
├── main.py                        # Experiment entry point (configure parameters here)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Installation

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify installation:**
   ```bash
   python -c "import gpflow; import tensorflow; print('Setup complete')"
   ```

## Usage

### Running Experiments

Edit `main.py` to configure your experiment parameters:

```python
if __name__ == "__main__":
    N_SAMPLES = 30  # Number of experimental samples
    
    configs = collections.OrderedDict([
        # Data configuration
        ("N_TRAIN", [200]),
        ("N_TEST", [100]),
        # ... more parameters
    ])
    
    # Execute experiments
    run(configs, n_samples=N_SAMPLES, num_cpus=3)
```

Then run:
```bash
python main.py
```

## Key Features

- **Multitask Learning**: Handles multiple related prediction tasks simultaneously
- **Heteroscedastic Uncertainty**: Captures input-dependent noise/variance
- **Sparse GP**: Uses inducing points for scalability
- **Multiple Backends**: Supports SVGP, WeightedElboSVGP models
- **Kernel Options**: LinearCoregionalization and SeparateIndependent kernels

## Model Components

### MHGP (src/models/gp.py)
Main Gaussian Process implementation with:
- Customizable kernels and likelihoods
- Sparse variational inference
- Multi-task learning support
- Heteroscedastic output variance modeling

### Kernels (src/models/kernel.py)
- `SeperateIndependent`: Task-independent kernels
- `LinearCoregionalization`: Task-correlated kernels with learnable coregionalization matrix

### Likelihoods (src/models/likelihood.py)
- `CustomSwitchedLikelihood`: Task-specific likelihood switching
- `WeightedElboSVGP`: Weighted ELBO optimization

## Configuration

Key experiment parameters in `main.py`:

| Parameter | Description |
|-----------|-------------|
| `N_TRAIN` | Number of training samples |
| `N_TEST` | Number of test samples |
| `N_CONSTRAINT` | Number of constraint samples |
| `X_DIM` | Input dimensionality |
| `model_type` | "SVGP" or "WeightedElboSVGP" |
| `kernel_gen` | Kernel generator (SI/LC with configuration) |
| `OPT_ITER` | Optimization iterations |
| `OPT_ITER_RATIO` | Warm-start optimization ratio |

## Results

Experiments generate:
- `{cfg_id}_record.csv` - Full experiment metadata and metrics
- `{cfg_id}_Y_pred.csv` - Predictions
- `{cfg_id}_Var_pred.csv` - Predicted variances

Results are organized by experiment ID (timestamp-based).

## Development

### Code Style
- Python 3.7+
- Following PEP 8 conventions
- Type hints recommended for new code

### Adding Custom Models
Inherit from `TreatmentEffectModel` base class in `src/models/__init__.py`

## Dependencies

- TensorFlow 2.6+
- GPflow 2.5+
- scikit-learn, pandas, numpy
- See `requirements.txt` for full list

## Author Notes

This implementation was developed for research in treatment effect estimation with flexible uncertainty quantification. The multitask framework allows modeling of related prediction tasks (e.g., different treatment arms) with shared information while maintaining task-specific heteroscedastic noise models.

## License

[Add your license here]
