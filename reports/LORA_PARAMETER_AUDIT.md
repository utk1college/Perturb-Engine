# Saved LoRA configuration audit
Inspected 24 October 2026. Adapter settings are saved artifacts, not proof of which adapter produced a particular result. Training scripts may have changed.

## Main: saved adapters
| Adapter directory | Rank | Alpha | Dropout | Targets |
|---|---:|---:|---:|---|
| benchmark/models/gemma-7b-syntactic-qlora | 16 | 32 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/llama3.1-8b-syntactic-qlora | 16 | 32 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/mistral-7b-balanced-qlora | 16 | 32 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/mistral-7b-syntactic-qlora-v2 | 16 | 32 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/mistral-7b-syntactic-qlora | 16 | 32 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/phi3-mini-syntactic-qlora | 32 | 64 | 0.05 | down_proj, gate_up_proj, o_proj, qkv_proj |
| benchmark/models/qwen2.5-7b-all-perturbations-qlora-v1 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-all-perturbations-qlora-v2 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v10 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v11 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v2 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v3 | 16 | 32 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v4 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v5 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v6 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora-v8 | 32 | 64 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |
| benchmark/models/qwen2.5-7b-syntactic-qlora | 16 | 32 | 0.05 | down_proj, gate_proj, k_proj, o_proj, q_proj, up_proj, v_proj |

## Saved training arguments
Read pickle opcode/scalar records without unpickling or executing object constructors. These document saved files; their association with a reported inference result is not independently established.

### benchmark/models/gemma-7b-syntactic-qlora/training_args.bin
```json
{
  "per_device_train_batch_size": 1,
  "num_train_epochs": 3,
  "learning_rate": 0.0002,
  "lr_scheduler_type": "linear",
  "warmup_steps": 0,
  "optim": "paged_adamw_8bit",
  "weight_decay": 0.0,
  "gradient_accumulation_steps": 8,
  "max_grad_norm": 1.0,
  "bf16": true,
  "fp16": false,
  "seed": 42
}
```

### benchmark/models/llama3.1-8b-syntactic-qlora/training_args.bin
```json
{
  "per_device_train_batch_size": 1,
  "num_train_epochs": 3,
  "learning_rate": 0.0002,
  "lr_scheduler_type": "linear",
  "warmup_steps": 0,
  "optim": "paged_adamw_8bit",
  "weight_decay": 0.0,
  "gradient_accumulation_steps": 8,
  "max_grad_norm": 1.0,
  "bf16": true,
  "fp16": false,
  "seed": 42
}
```

### benchmark/models/mistral-7b-syntactic-qlora/training_args.bin
```json
{
  "per_device_train_batch_size": 1,
  "num_train_epochs": 3,
  "learning_rate": 0.0002,
  "lr_scheduler_type": "linear",
  "warmup_steps": 0,
  "optim": "paged_adamw_8bit",
  "weight_decay": 0.0,
  "gradient_accumulation_steps": 8,
  "max_grad_norm": 1.0,
  "bf16": true,
  "fp16": false,
  "seed": 42
}
```

### benchmark/models/qwen2.5-7b-syntactic-qlora/training_args.bin
```json
{
  "per_device_train_batch_size": 1,
  "num_train_epochs": 3,
  "learning_rate": 0.0002,
  "lr_scheduler_type": "linear",
  "warmup_steps": 0,
  "optim": "paged_adamw_8bit",
  "weight_decay": 0.0,
  "gradient_accumulation_steps": 8,
  "max_grad_norm": 1.0,
  "bf16": true,
  "fp16": false,
  "seed": 42
}
```

## Science-question final configuration
Research branch: codex/mixed-perturbation-recovery.

### protocol.json
```json
{
  "seeds": [
    42,
    123,
    2026
  ],
  "rank": 16,
  "alpha": 32,
  "dropout": 0.05,
  "effective_batch": 16,
  "max_sequence_cap": 2048
}
```

### final_config.json
```json
{
  "protocol_hash": "0d6d8f4c8d309e932ea5ccd59794d7cfe64ccb33f7e543037132ca50a192dff5",
  "selections": {
    "qwen": {
      "lr": 2e-05,
      "epochs": 2,
      "selection_hash": "cd4b6bb3c288707fdfac4c8414b04315a8fcafb48c9c62261cb6cf684a2d2d58"
    },
    "llama": {
      "lr": 5e-05,
      "epochs": 2,
      "selection_hash": "6eab115ac34ade91756c7a009f786f77fd5a7119cdfa3a39c4f16f0ec83c5fc6"
    }
  },
  "seeds": [
    42,
    123,
    2026
  ],
  "arm": "augmented"
}
```

## Source/artifact discrepancy
Current Mistral source: learning rate 5e-5, two epochs, cosine schedule, warmup 10 steps, weight decay 0.01. Its unsuffixed saved training_args.bin instead records 2e-4, three epochs, linear schedule, warmup zero, weight decay zero. Do not identify either as the verified settings behind a particular inference output without matching run provenance.
Current Qwen syntactic source writes v2 (rank 32/alpha 64, LR 1e-4, three epochs); the unsuffixed historical adapter is rank 16/alpha 32 with saved LR 2e-4, three epochs.
Other version folders without saved training arguments do not establish their learning rates or epoch counts.
