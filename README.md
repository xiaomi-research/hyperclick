# HyperClick: Advancing Reliable GUI Grounding via Uncertainty Calibration

<p align="center">
🤗 <a href="https://huggingface.co/SeerRay-Lab/Qwen2.5-VL-7B-HyperClick">HyperClick</a> · 📑 <a href="https://arxiv.org/pdf/2510.27266">Paper</a> ⭐ <a href="https://github.com/xiaomi-research/hyperclick">GitHub</a>
</p>


## Overview
![Framework of HyperClick](assets/Framework.png)

Autonomous Graphical User Interface (GUI) agents rely on accurate GUI grounding, which maps language instructions to on-screen coordinates, to execute user commands. However, current models, whether trained via supervised fine-tuning (SFT) or reinforcement fine-tuning (RFT), lack self-awareness of their capability boundaries, leading to overconfidence and unreliable predictions. We first systematically evaluate probabilistic and verbalized confidence in general and GUI-specific models, revealing a misalignment between confidence and actual accuracy, which is particularly critical in dynamic GUI automation tasks, where single errors can cause task failure. To address this, we propose HyperClick, a novel framework that enhances reliable GUI grounding through uncertainty calibration. HyperClick introduces a dual reward mechanism, combining a binary reward for correct actions with a truncated Gaussian–based spatial confidence modeling, calibrated using the Brier score. This approach jointly optimizes grounding accuracy and confidence reliability, fostering introspective self-criticism. Extensive experiments on seven challenge benchmarks show that HyperClick achieves state-of-the-art performance while providing well-calibrated confidence. By enabling explicit confidence calibration and introspective self-criticism, HyperClick reduces overconfidence and supports more reliable GUI automation.

## News

🚀 **[2025-10-30]** Our paper "Advancing Reliable GUI Grounding via Uncertainty Calibration" is now available on arXiv.

## Evaluation

| **Model** | **Size** | **SS** | **SS2** | **SSP** | **MMG** | **I2E** | **CAG** | **UIV** |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **General Models** |||||||||
| GPT-4o | - | 18.8 | 20.1 | 0.8 | 2.9 | - | 21.0 | 1.4 |
| Claude | - | 83.0 | - | 17.1 | 4.7 | - | - | 8.3 |
| Qwen2-VL | 7B | 42.9 | - | - | - | 48.7 | - | 2.7 |
| Qwen2.5-VL | 3B | 55.5 | 80.9 | 16.1 | - | 41.7 | - | - |
| Qwen2.5-VL | 7B | 84.7 | 88.8 | 26.8 | 33.9 | 53.8 | 59.6 | 0.9 |
| Intern3VL | 8B | 79.5 | 81.4 | - | - | - | - | - |
| MiMo-VL | 7B | 85.6 | 88.3 | 41.9 | - | - | - | - |
| **GUI-specific Models (SFT)** |||||||||
| CogAgent | 18B | 47.4 | - | 7.7 | - | - | - | 8.9 |
| SeeClick | 9.6B | 53.4 | 55.1 | 1.1 | - | 26.4 | - | 5.4 |
| Aria-UI | 25.3B | 82.4 | - | 11.3 | - | - | - | 10.1 |
| ShowUI | 2B | 75.1 | 77.3 | 7.7 | 16.0 | 41.5 | - | 5.9 |
| UGround | 7B | 73.3 | - | 16.5 | - | 16.5 | - | 8.8 |
| UGround-V1 | 2B | 77.7 | - | - | - | 57.4 | - | 12.9 |
| UGround-V1 | 7B | 86.3 | - | 31.1 | 65.7 | 70.3 | - | 23.2 |
| OS-Atlas | 4B | 70.1 | 71.9 | 3.7 | - | 44.3 | - | - |
| OS-Atlas | 7B | 82.5 | 84.1 | 18.9 | 41.4 | 58.6 | 57.2 | 9.0 |
| Aguvis | 7B | 84.4 | - | - | 45.7 | 53.2 | 68.7 | 13.7 |
| Aguvis | 72B | 89.2 | - | - | - | - | - | - |
| UI-TARS | 7B | 82.3 | 84.7 | 27.7 | - | 27.7 | - | - |
| UI-TARS | 7B | 89.5 | 91.6 | 35.7 | - | 61.4 | 61.8 | 17.6 |
| UI-TARS | 72B | 88.4 | 90.3 | 38.1 | 74.3 | 73.7 | - | 25.5 |
| TongUI | 3B | 83.6 | 85.5 | 18.0 | - | - | - | 15.4 |
| TongUI | 7B | 86.0 | 88.7 | 24.7 | - | - | - | 18.0 |
| GUI-Actor | 2B | 86.5 | 88.6 | 42.2 | - | - | - | - |
| GUI-Actor | 7B | 88.3 | 89.5 | 44.6 | - | - | - | - |
| JEDI | 3B | - | 88.6 | 36.1 | - | - | - | 19.0 |
| JEDI | 7B | - | 91.7 | 39.5 | - | - | - | 25.2 |
| **GUI-specific Models (RFT)** |||||||||
| UI-R1 | 3B | 83.3 | 85.4 | 17.8 | - | - | 58.5 | - |
| UI-R1-E | 3B | 89.2 | 89.5 | 33.5 | - | - | - | - |
| GUI-R1 | 3B | - | - | 28.6 | - | - | - | - |
| GUI-R1 | 7B | - | - | 31.3 | - | - | - | - |
| InfiGUI-R1 | 3B | 87.5 | - | 35.7 | - | 69.7 | - | - |
| GUI-G1 | 3B | 90.3 | - | 37.1 | - | - | - | - |
| SE-GUI | 7B | 88.2 | 90.3 | 47.3 | - | - | - | - |
| LPO | 8B | - | 90.5 | - | - | - | - | - |
| GUI-G² | 7B | **92.0** | 93.3 | 47.5 | - | - | - | - |
| **Ours** |||||||||
| HyperClick | 3B | 88.5 | 90.6 | 41.3 | 71.4 | 71.8 | 81.0 | 19.6 |
| HyperClick | 7B | 91.5 | **93.7** | **48.2** | **79.6** | **76.5** | **82.9** | **25.7** |


## Quick Start

### Installation

```bash
pip install -r requirements.txt
bash setup.sh
```

### Data preparation
We provide example templates for input formats
- Grounding annotations: `examples/grounding_meta_format.json`

### Reinforcement Fine-Tuning
```bash
bash src/open-r1-multimodal/run_hyperclick_3b.sh
bash src/open-r1-multimodal/run_hyperclick_7b.sh
```

### Reward 
The reward implementation can be found in:
```
src/open-r1-multimodal/src/open_r1/hyperclick.py
```

Key components:
- **Format Reward**: Validates that the model output follows the correct format `<point>[x,y]</point><confidence>conf</confidence>`. Returns 1.0 for properly formatted outputs, 0.0 otherwise.
- **Accuracy Reward**: Evaluates spatial accuracy by checking if the predicted point coordinates fall within the ground truth bounding box. Returns 1.0 for correct predictions, 0.0 for incorrect ones.
- **Confidence Reward**: The heart of HyperClick's uncertainty calibration approach! 🌟 This sophisticated reward mechanism goes beyond simple accuracy to teach the model to be introspectively aware of its own capabilities. It implements a dual reward system that combines:

  - **🎯 Spatial Accuracy Component**: Provides binary rewards (1.0 for correct predictions, 0.0 for incorrect ones) to ensure the model learns to make accurate predictions
  
  - **📊 Gaussian-based Confidence Modeling**: Uses a carefully designed truncated Gaussian distribution (with α=1/6) centered on the ground truth bounding box to model the ideal spatial confidence distribution. This creates a "confidence landscape" that reflects how certain the model should be based on spatial proximity to the target.
  
  - **⚖️ Brier Score Calibration**: Implements a sophisticated calibration mechanism that penalizes overconfidence by comparing the model's predicted confidence with the fitted Gaussian distribution. This encourages the model to provide well-calibrated confidence estimates.
  
  - **🚫 Overconfidence Penalty**: Actively discourages the model from being overly confident when it's wrong. The higher the confidence on an incorrect prediction, the more the reward is reduced, teaching the model to be more humble and self-critical.
  
  This elegant combination enables HyperClick to achieve both high accuracy and reliable confidence estimation, making GUI automation more trustworthy and robust! ✨ 

## TODO

- [x] Release Paper
- [x] Release Training Framework
- [ ] Release Training Data
- [ ] Release Full Models

## Acknowledgement

We would like to express our gratitude for the following open-source projects: [Open-R1](https://github.com/huggingface/open-r1), [VLM-R1](https://github.com/om-ai-lab/VLM-R1), [Qwen2.5-VL](https://github.com/QwenLM/Qwen3-VL), [vLLM](https://github.com/vllm-project/vllm) and [GUI-G2](https://github.com/ZJU-REAL/GUI-G2)

## Citation

Please consider citing this work if you find it helpful.
```bib
@inproceedings{
    anonymous2025hyperclick,
    title={HyperClick: Advancing Reliable {GUI} Grounding via Uncertainty Calibration},
    author={Anonymous},
    booktitle={Submitted to The Fourteenth International Conference on Learning Representations},
    year={2025},
    url={https://openreview.net/forum?id=pXYwksqDyE},
    note={under review}
}
```