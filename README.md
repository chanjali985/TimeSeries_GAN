# Multi-Conditional TimeGAN for Load-Based Synthetic Data Generation

This project implements a **Multi-Conditional TimeGAN** model that generates synthetic time series data based on different CPU load conditions. The model is specifically designed to create realistic synthetic data that maintains the statistical properties and temporal patterns of real system monitoring data while allowing control over the target load levels.

## 🎯 Key Features

- **Load-Aware Generation**: Generate synthetic data for specific CPU load conditions (30%, 60%, 90%)
- **Multi-Conditional Training**: Model trained on data from multiple load regimes simultaneously
- **Load Alignment**: Ensures generated sequences match target load conditions
- **Comprehensive Evaluation**: Load-aware evaluation comparing synthetic vs real data for each load condition
- **Visualization**: Rich visualizations for analysis and comparison

## 📁 Project Structure

```
TimeGAN_Model/
├── config/
│   └── timegan_config.json          # Configuration parameters
├── data/
│   ├── raw_data.csv                 # Original system monitoring data
│   ├── processed_data.csv           # Preprocessed data
│   ├── timegan_sequences.npy        # Load-aware training sequences
│   ├── load_sequences.npz           # Load-specific real sequences
│   ├── synthetic_timegan_*.csv      # Generated data per load
│   └── synthetic_data_all.csv       # Combined synthetic data
├── models/
│   ├── timegan_generator_best.h5    # Best trained generator
│   ├── timegan_embedder.h5          # Embedder model
│   ├── timegan_recovery.h5          # Recovery model
│   ├── timegan_supervisor.h5        # Supervisor model
│   └── timegan_discriminator.h5     # Discriminator model
├── scripts/
│   ├── preprocess_timegan.py        # Load-aware data preprocessing
│   ├── train_timegan.py             # Multi-conditional training
│   ├── generate_timegan.py          # Load-controlled generation
│   ├── evaluate_load_aware.py       # Load-aware evaluation
│   └── analyze_data_quality.py      # Data quality analysis
├── demo/                            # Demo and debugging scripts
├── main.py                          # Complete pipeline runner
└── requirements.txt                 # Dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
python main.py
```

This will execute the full pipeline:

1. **Preprocessing**: Create load-aware training sequences
2. **Training**: Train multi-conditional TimeGAN model
3. **Generation**: Generate synthetic data for each load condition
4. **Evaluation**: Comprehensive load-aware evaluation
5. **Analysis**: Data quality assessment

### 3. Individual Scripts

You can also run individual components:

```bash
# Preprocess data with load awareness
python scripts/preprocess_timegan.py

# Train the multi-conditional model
python scripts/train_timegan.py

# Generate synthetic data for specific loads
python scripts/generate_timegan.py

# Evaluate with load-aware metrics
python scripts/evaluate_load_aware.py
```

## ⚙️ Configuration

The `config/timegan_config.json` file contains all configuration parameters:

```json
{
  "sequence_length": 24,
  "features": ["cpu_util_percent", "memory", "power"],
  "batch_size": 64,
  "epochs": 200,
  "hidden_dim": 24,
  "noise_dim": 64,
  "load_conditions": [30, 60, 90],
  "load_bins": {
    "low": [0, 40],
    "medium": [40, 70],
    "high": [70, 100]
  },
  "conditioning": {
    "method": "multi_condition",
    "weight": 10.0,
    "temperature": 1.0
  },
  "training": {
    "load_balanced": true,
    "samples_per_load": 8000,
    "validation_split": 0.1
  }
}
```

### Key Parameters:

- **`load_conditions`**: Target CPU load percentages for generation
- **`conditioning.weight`**: Weight for load alignment loss
- **`training.samples_per_load`**: Number of sequences per load condition
- **`sequence_length`**: Length of time series sequences (24 time steps = 24 minutes)

## 🔧 How It Works

### 1. Load-Aware Preprocessing

The preprocessing step categorizes real data sequences by their average CPU load and assigns them to the nearest target load condition:

```python
# Each sequence is assigned to the closest load condition
for load in load_conditions:
    distance = abs(avg_cpu_load - load)
    if distance < min_distance:
        target_load = load
```

### 2. Multi-Conditional Training

The model is trained on sequences from all load conditions simultaneously, with a conditioning mechanism that ensures generated sequences match their target loads:

- **Load Condition Input**: Each sequence includes a load condition feature
- **Load Alignment Loss**: Ensures generated CPU utilization matches target
- **Balanced Training**: Equal representation of all load conditions

### 3. Load-Controlled Generation

During generation, you can specify the target load condition:

```python
# Generate for specific load
synthetic_data = generate_synthetic_sequences(
    load_percent=60,  # Target 60% CPU load
    num_samples=8000,
    temperature=1.0   # Controls randomness
)
```

### 4. Load-Aware Evaluation

The evaluation compares synthetic data against real data from the same load conditions:

- **Load Alignment**: How well generated CPU matches target
- **Distribution Similarity**: Wasserstein distance, KS test
- **Temporal Patterns**: Time series correlation analysis

## 📊 Output Files

### Generated Data

- `data/synthetic_timegan_30.csv` - Low load (30%) synthetic data
- `data/synthetic_timegan_60.csv` - Medium load (60%) synthetic data
- `data/synthetic_timegan_90.csv` - High load (90%) synthetic data
- `data/synthetic_data_all.csv` - Combined synthetic data

### Evaluation Results

- `data/load_aware_metrics.csv` - Detailed evaluation metrics
- `data/load_aware_evaluation_summary.png` - Summary visualization
- `data/load_comparison.png` - Load comparison plots
- `data/load_*_comparison.png` - Per-load real vs synthetic comparison

### Visualizations

- `data/synthetic_visualization_*.png` - Per-load data analysis
- `data/load_comparison.png` - CPU distribution comparison

## 📈 Evaluation Metrics

The load-aware evaluation provides comprehensive metrics:

### Load Alignment

- **CPU Alignment Error**: Difference between target and generated CPU load
- **Load Consistency**: Standard deviation of generated CPU load

### Distribution Similarity

- **Wasserstein Distance**: Measures distribution similarity
- **Kolmogorov-Smirnov Test**: Statistical similarity test
- **Pearson Correlation**: Linear correlation between real and synthetic

### Quality Metrics

- **Mean Squared Error (MSE)**: Reconstruction quality
- **Mean Absolute Error (MAE)**: Absolute difference
- **Feature Statistics**: Mean, std, percentiles comparison

## 🎛️ Advanced Usage

### Custom Load Conditions

To generate for different load conditions, modify the config:

```json
{
  "load_conditions": [20, 40, 60, 80, 95]
}
```

### Temperature Control

Adjust generation randomness:

```python
# More deterministic
synthetic = generate_synthetic_sequences(60, temperature=0.5)

# More random
synthetic = generate_synthetic_sequences(60, temperature=2.0)
```

### Conditional Generation

Generate sequences with specific characteristics:

```python
# Generate high-load sequences
high_load_data = generate_synthetic_sequences(90, num_samples=10000)

# Generate low-load sequences
low_load_data = generate_synthetic_sequences(30, num_samples=10000)
```

## 🔍 Troubleshooting

### Common Issues

1. **Poor Load Alignment**: Increase `conditioning.weight` in config
2. **Mode Collapse**: Increase diversity loss weight or temperature
3. **Training Instability**: Reduce learning rates or increase batch size
4. **Memory Issues**: Reduce `samples_per_load` or `batch_size`

### Debug Scripts

Use the demo scripts for debugging:

```bash
python demo/debug_model_output.py    # Check model outputs
python demo/diagnose_and_plot.py     # Analyze training progress
python demo/test_data_check.py       # Validate data format
```

## Technical Details

### Model Architecture

- **Embedder**: LSTM-based encoder for real sequences
- **Generator**: LSTM-based generator with load conditioning
- **Supervisor**: LSTM-based temporal supervisor
- **Recovery**: LSTM-based decoder
- **Discriminator**: LSTM-based discriminator with load awareness

### Loss Functions

- **Reconstruction Loss**: MSE between real and reconstructed sequences
- **Adversarial Loss**: Binary cross-entropy for real/fake classification
- **Load Alignment Loss**: MSE between target and generated CPU load
- **Diversity Loss**: Negative standard deviation to prevent mode collapse

### Training Strategy

- **Multi-Conditional**: Trained on all load conditions simultaneously
- **Balanced Sampling**: Equal representation of load conditions
- **Early Stopping**: Based on validation load alignment loss
- **Gradient Clipping**: Prevents training instability

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Based on the TimeGAN architecture by Yoon et al.
- Adapted for multi-conditional generation
- Enhanced with load-aware evaluation metrics
