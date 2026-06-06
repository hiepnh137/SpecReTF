# SpecReTF: Spectral Retrieval-Augmented Time Series Forecasting

SpecReTF is a retrieval-augmented framework for long-term time series forecasting. It uses Short-Time Fourier Transform (STFT) to characterize the spectral distribution of time series windows and retrieves the most similar historical patterns at inference time, combining retrieved forecasts with a direct linear projection.

The code is built on top of [Time-Series-Library](https://github.com/thuml/Time-Series-Library).

---

## Requirements

- Python 3.9+
- PyTorch 1.10+
- numpy
- pandas
- tqdm
- scikit-learn
- transformers (for multimodal variants)

Install dependencies:
```bash
pip install torch numpy pandas tqdm scikit-learn transformers
```

---

## Data Preparation

1. Create a `./data/` directory.
2. Download the benchmark datasets (ETTh1, ETTh2, ETTm1, ETTm2, Weather, Exchange, Electricity) and place them under `./data/unimodal/`.

Standard ETT datasets are available from the [ETDataset repository](https://github.com/zhouhaoyi/ETDataset).

---

## Usage

### Training and Evaluation

Run the main entry point with the required arguments:

```bash
python run.py \
  --pipeline STFTRAFT \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path ./data/unimodal/ETT-small/ \
  --data_path ETTh1.csv \
  --model_id ETTh1_720_96 \
  --model STFTRAFT \
  --data ETTh1 \
  --features M \
  --seq_len 720 \
  --pred_len 96 \
  --enc_in 7 --dec_in 7 --c_out 7 \
  --channel_independence 1 \
  --n_period 1 \
  --window_size 16 \
  --hop_size 8 \
  --alpha 0.05 \
  --learning_rate 0.001 \
  --bz1 128 --bz2 64
```

### Reproducing Paper Results

Pre-configured scripts for all datasets and prediction horizons are provided under `scripts/stftraft/sub_scripts/`. For example:

```bash
bash scripts/stftraft/sub_scripts/ETTh1.sh
bash scripts/stftraft/sub_scripts/ETTh2.sh
bash scripts/stftraft/sub_scripts/weather.sh
bash scripts/stftraft/sub_scripts/electricity.sh
bash scripts/stftraft/sub_scripts/exchange.sh
```

---

## Key Arguments

| Argument | Description | Default |
|---|---|---|
| `--model` | Model name (`STFTRAFT`, `RAFT`, `ReSpecTF`, ...) | `RAFT` |
| `--seq_len` | Input sequence length | 96 |
| `--pred_len` | Prediction horizon | 96 |
| `--n_period` | Number of spectral periods to retrieve | 3 |
| `--topm` | Number of top-m retrieved candidates | 20 |
| `--window_size` | STFT window size | 16 |
| `--hop_size` | STFT hop size | 8 |
| `--alpha` | Retrieval similarity threshold | 0.1 |
| `--channel_independence` | 1 = channel-independent, 0 = channel-dependent | 1 |

---

## Model Variants

| Model | Description |
|---|---|
| `STFTRAFT` | Main model: STFT-based spectral retrieval + linear forecasting head |
| `RAFT` | Base retrieval-augmented forecasting (frequency-domain) |
| `ReSpecTF` | Multimodal variant with text conditioning |
| `SpecTF` | Spectral Transformer backbone |
| `FreqBandRAFT` | Frequency-band-wise retrieval variant |

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

Portions of this codebase are adapted from [Time-Series-Library](https://github.com/thuml/Time-Series-Library) (MIT License).
