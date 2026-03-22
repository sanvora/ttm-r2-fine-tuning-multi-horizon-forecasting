# TinyTimeMixer Financial Fine-Tuning

> Fine-tuning IBM's TinyTimeMixer foundation model (0.81M params) for financial forecasting. Documents engineering challenges when adapting a tiny but purpose-built time series model to financial data.

## What this demonstrates

**Tiny foundation models can work for complex domains.** At 0.81M parameters, TTM proves that architecture matters more than scale for time series. This project shows how to adapt it to financial data while handling real engineering challenges.

**Key problems solved:**
- Config validation prevents wasted training (horizon=20 checkpoint rejected when model expects 96)
- Extreme value clipping (val max abs: 7376 → clipped to ±50)
- Fast data loading (2s via GPU Polars for large datasets)
- Production inference with minimal memory footprint

The focus was reliable deployment, not just validation metrics.

---

## Model specifications

**TinyTimeMixer stats:**
- **Parameters**: 0.81M — tiny but purpose-built for time series
- **Architecture**: Mixer-based (no attention) → linear scaling with sequence length
- **Prediction length**: 96 steps (native, kept intact)
- **Context length**: 512 steps
- **Fine-tuning approach**: Full model (not LoRA) due to small size

**Why TTM over alternatives:**
- **vs TimesFM (200M)**: 247x smaller → faster inference, easier deployment
- **vs PatchTST**: Foundation model pre-training → better generalization
- **vs Chronos**: Better fine-tuning support for specific domains

---

## Three debugging iterations

### v1: Manual output head replacement
**Result**: Training stalled, loss plateau at 0.89
**Root cause**: Replaced 96-step head with 20-step head → model fought its pre-trained knowledge
**Fix**: Use `get_model()` to load the correct pretrained variant with native 96-step output intact — train on all 96 steps, slice at inference time for each decision horizon

### v2: Config validation system
**Result**: Clean restart, no wasted epochs on incompatible checkpoints
**Detection**: `horizon=20 checkpoint rejected, starting fresh`
**Lesson**: Always validate model config vs checkpoint config before loading

### v3: Extreme value handling
**Result**: Stable training, production-ready preprocessing
**Discovery**: `Val max abs before clip: 7376` — normalization explodes on regime shifts
**Solution**: Clip at ±50 after scaling — preserves real signals, removes artifacts

---

## Pipeline architecture

```mermaid
graph TD
    A[Financial Data Sources] --> B[Fast Loading<br/>2s via GPU Polars]
    B --> C[Feature Engineering<br/>~125 features]
    C --> D[Normalization<br/>Per-ticker scaling]
    D --> E{Extreme Values?<br/>abs > 7376}
    E -->|Yes| F[Clip to ±50<br/>Remove artifacts]
    E -->|No| G[Keep original]
    F --> H[TTM Input Format]
    G --> H
    H --> I[TinyTimeMixer<br/>0.81M params]
    I --> J[96-step Output<br/>Native horizon]
    J --> L[Loss Computation<br/>Full 96-step MSE]

    M[Config Validation] --> I
    M --> N{Checkpoint Compatible?}
    N -->|No| O[Reject & Start Fresh<br/>Prevents wasted epochs]
    N -->|Yes| P[Load & Continue]

    style I fill:#e1f5fe
    style F fill:#fff3e0
    style O fill:#ffebee
```

---

## Repository structure

```
├── notebooks/
│   └── ttm-r2-fine-tuning.ipynb    # Complete engineering walkthrough
├── src/
│   ├── training/
│   │   ├── model_loader.py          # Config validation + proper TTM loading
│   │   └── trainer.py               # Full fine-tuning (not LoRA)
│   └── processing/
│       └── dataset.py               # Robust preprocessing pipeline
└── configs/
    └── ttm_financial.yaml           # Hyperparameters for financial domain
```

**Start here**: [ttm-r2-fine-tuning.ipynb](notebooks/ttm-r2-fine-tuning.ipynb)

---

## Quick setup

1. **Install TTM from source**
   ```bash
   pip install git+https://github.com/ibm-granite/granite-tsfm.git
   pip install torch polars pyarrow pandas numpy
   ```

2. **Load model correctly** (preserve native architecture)
   ```python
   from tsfm_public import get_model
   model = get_model(
       model_path='ibm-granite/granite-timeseries-ttm-r2',
       context_length=512,
       prediction_length=96  # Keep native, don't replace head
   )
   ```

3. **Fast data loading** (GPU Polars)
   ```python
   # 2-second loading for large financial datasets
   df = pl.scan_parquet('financial_data.parquet').collect()
   ```

4. **Robust preprocessing**
   ```python
   # Handle extreme values from regime shifts
   processed = preprocessor.fit_transform(train_data)
   processed = np.clip(processed, -50, 50)  # Critical for stability
   ```

5. **Train with config validation**
   ```python
   # Automatic checkpoint compatibility checking
   trainer = Trainer(model, config_validation=True)
   trainer.train()  # Will reject incompatible checkpoints
   ```

---

## Performance results

| Metric | Value | Note |
|--------|-------|------|
| **Model size** | 0.81M params | 247x smaller than TimesFM |
| **Inference time** | ~15ms (RTX 4090) | Minimal compute requirements |
| **Memory usage** | ~500MB GPU | Fits on any modern GPU |
| **Data loading** | 2s | GPU Polars optimization |
| **Max abs values** | 7376 → 50 | Clipping prevents explosions |

**Key insight**: Engineering around a tiny model's constraints often yields better production systems than scaling up.

---

## Technical architecture

**Model design choices:**
- **Native 96-step output**: Extract needed horizon rather than modifying architecture
- **Mixer architecture**: O(n) scaling vs O(n²) attention → handles long sequences efficiently
- **Full fine-tuning**: 0.81M params small enough to update all weights

**Financial adaptations:**
- Multi-source feature integration (macro + micro + sentiment)
- Regime-aware preprocessing (clip extreme normalized values)
- Production monitoring (drift detection, performance tracking)

**Deployment considerations:**
- Minimal hardware requirements (runs on single GPU, any size)
- Fast inference suitable for real-time trading decisions
- Simple architecture → fewer failure modes in production

---

## Engineering lessons

**Config validation saves time.** Detecting incompatible checkpoints immediately prevents wasted training epochs. Always check model architecture vs saved config.

**Extreme value clipping is not cheating.** In financial data, scaled values >50 are normalization artifacts from regime shifts, not real signals. Clipping preserves meaningful movements while removing numerical instability.

**Small models force better engineering.** With only 0.81M parameters, you can't rely on model capacity to overcome poor data preprocessing. This constraint leads to more robust systems.

**Data loading optimization matters.** 2-second loading vs 30+ seconds enables faster iteration during development and reduces deployment complexity.

---

## Adaptation guide

**For other time series domains:**
- Keep 96-step native output, extract what you need
- Adjust clipping thresholds based on your data's extreme values
- Preserve the config validation system

**For different model sizes:**
- Larger models (TimesFM): Consider LoRA instead of full fine-tuning
- Smaller models: Full fine-tuning often works better than parameter-efficient methods

**For production deployment:**
- TTM's small size enables edge deployment
- Fast inference supports real-time applications
- Minimal memory footprint reduces infrastructure costs

---

## Why this approach works

**Foundation models embed domain knowledge, even tiny ones.** TTM's 0.81M parameters learned time series patterns from diverse data. Fine-tuning adapts this knowledge rather than learning from scratch.

**Constraints drive innovation.** The small parameter budget forces careful feature engineering and robust preprocessing — skills that transfer to larger models.

**Engineering quality beats model scale.** A well-engineered 0.81M parameter system often outperforms a poorly-engineered 200M parameter system in production.

---

## Focus: Process over results

This repository documents **how to debug foundation model fine-tuning**, not just final accuracy numbers. The notebook shows:

- Config mismatch detection and handling
- Extreme value identification and mitigation
- Performance optimization (data loading, memory usage)
- Production deployment considerations

**Goal**: Transferable debugging skills for any foundation model fine-tuning project.