# SSL-DiT

Code for **SSL-DiT: Saudi Sign Language Video Generation Using Multi-Condition Diffusion Transformers**.

SSL-DiT generates continuous Saudi Sign Language videos from text and a reference image. A GPT predicts multi-condition motion tokens (following SignViP) from text, and the decoded conditions guide a pretrained Wan2.1-Fun-V1.1-1.3B-Control DiT through a control latent and PoseAdaLN.

## Training stages

| Stage | Script | Config |
|---|---|---|
| 1. Conditioner (condition encoder, projections, PoseAdaLN) | `train_padaln_dit_multi_cond.py` | `configs/padaln/padaln_{short,full}_isharah1000.yaml` |
| 2. LoRA refinement of the DiT | `train_stage2_dit_lora.py` | `configs/padaln/stage2_dit_lora_isharah1000.yaml` |
| 3. FSQ | `train_fsq_endpoints.py` | `configs/final/train_fsq.yaml` |
| 4. Text-to-token GPT | `extract_fsq_tokens.py`, `train_multihead_t2vqpgpt.py` | `configs/final/train_gpt.yaml` |

## Evaluation

- `combined_t2s_eval.py`: text to video with the full pipeline (`configs/final/eval_t2s.yaml`, `configs/final/ssldit_generator.yaml`)
- `evaluate_corrnet.py`: back-recognition with CorrNet+

Paths in the configs point to our cluster and need to be changed.

## Acknowledgements

Built on [SignViP](https://github.com/umnooob/signvip) and [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio). `diffsynth/` is a modified copy of DiffSynth-Studio (Apache-2.0, see `diffsynth/LICENSE`).
