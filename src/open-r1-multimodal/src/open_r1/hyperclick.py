# Copyright 2025 Xiaomi Corporation. All rights reserved.
# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# import debugpy
# try:
#     # 5678 is the default attach port in the VS Code debug configurations. Unless a host and port are specified, host defaults to 127.0.0.1
#     debugpy.listen(("localhost", 9501))
#     print("Waiting for debugger attach")
#     debugpy.wait_for_client()
# except Exception as e:
#     pass

import os
import re
import numpy as np
from scipy.stats import multivariate_normal
import re
import logging
import ast
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional

from PIL import Image
from torch.utils.data import Dataset
from transformers import Qwen2VLForConditionalGeneration

# from math_verify import parse, verify
from trainer import VLMGRPOTrainer
from vlm_modules import *

from trainer import VLMGRPOTrainer, GRPOConfig
from trl import ModelConfig, ScriptArguments, TrlParser, get_peft_config
from transformers import TrainingArguments
import yaml
import json
import random
import math

# ----------------------- Fix the flash attention bug in the current version of transformers -----------------------
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionFlashAttention2, apply_rotary_pos_emb_flashatt, flash_attn_varlen_func
import torch
from typing import Tuple
import logging
import torch.distributed as dist  
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from filelock import FileLock


def custom_forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        # print(111, 222, 333, 444, 555, 666, 777, 888, 999)
        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `rotary_pos_emb` (2D tensor of RoPE theta values), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.54 `rotary_pos_emb` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos = emb.cos().float()
            sin = emb.sin().float()
        else:
            cos, sin = position_embeddings
            # Add this
            cos = cos.to(torch.float)
            sin = sin.to(torch.float)
        q, k = apply_rotary_pos_emb_flashatt(q.unsqueeze(0), k.unsqueeze(0), cos, sin)
        # q, k = apply_rotary_pos_emb_flashatt(q.unsqueeze(0), k.unsqueeze(0))
        q = q.squeeze(0)
        k = k.squeeze(0)

        max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max().item()
        attn_output = flash_attn_varlen_func(q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen).reshape(
            seq_length, -1
        )
        attn_output = self.proj(attn_output)
        return attn_output

Qwen2_5_VLVisionFlashAttention2.forward = custom_forward


# ----------------------- Main Script -----------------------
@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """

    reward_funcs: list[str] = field(
        default_factory=lambda: ["format"],
        metadata={"help": "List of reward functions. Possible values: 'point', 'format'"},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Root directory of the image"},
    )
    max_anyres_num: Optional[int] = field(
        default=12,
        metadata={"help": "Maximum number of anyres blocks for the image (for InternVL)"},
    )


@dataclass
class GRPOModelConfig(ModelConfig):
    freeze_vision_modules: bool = False


SYSTEM_PROMPT = (
    "A conversation between User and Assistant. The user asks a question, and the Assistant solves it. The assistant "
    "first thinks about the reasoning process in the mind and then provides the user with the answer. The reasoning "
    "process and answer are enclosed within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think><answer> answer here </answer>"
)

class LazySupervisedDataset(Dataset):
    def __init__(self, data_path: str, script_args: GRPOScriptArguments):
        super(LazySupervisedDataset, self).__init__()
        self.script_args = script_args
        self.list_data_dict = []

        if data_path.endswith(".yaml"):
            with open(data_path, "r") as file:
                yaml_data = yaml.safe_load(file)
                datasets = yaml_data.get("datasets")

                for data in datasets:
                    json_path = data.get("json_path")
                    sampling_strategy = data.get("sampling_strategy", "all")
                    sampling_number = None

                    if json_path.endswith(".jsonl"):
                        cur_data_dict = []
                        with open(json_path, "r") as json_file:
                            for line in json_file:
                                cur_data_dict.append(json.loads(line.strip()))
                    elif json_path.endswith(".json"):
                        with open(json_path, "r") as json_file:
                            cur_data_dict = json.load(json_file)
                    else:
                        raise ValueError(f"Unsupported file type: {json_path}")

                    if ":" in sampling_strategy:
                        sampling_strategy, sampling_number = sampling_strategy.split(":")
                        if "%" in sampling_number:
                            sampling_number = math.ceil(int(sampling_number.split("%")[0]) * len(cur_data_dict) / 100)
                        else:
                            sampling_number = int(sampling_number)

                    # Apply the sampling strategy
                    if sampling_strategy == "first" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[:sampling_number]
                    elif sampling_strategy == "end" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[-sampling_number:]
                    elif sampling_strategy == "random" and sampling_number is not None:
                        random.shuffle(cur_data_dict)
                        cur_data_dict = cur_data_dict[:sampling_number]
                    print(f"Loaded {len(cur_data_dict)} samples from {json_path}")
                    self.list_data_dict.extend(cur_data_dict)
        else:
            raise ValueError(f"Unsupported file type: {data_path}")

    def __len__(self):
        return len(self.list_data_dict)

    def __getitem__(self, i):
        # Format into conversation
        def make_conversation(example):
            return {
                "prompt": [
                    # {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": example["instruction"]},
                ],
            }

        def make_conversation_image(example):
            return {
                "prompt": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": 'Point to the element related to the instruction \"{}\" on the screenshot with your confidence.'.format(example["instruction"])},
                        ],
                    },
                ],
            }

        example = self.list_data_dict[i]
        image_root = self.script_args.image_root
        if 'image_path' in example:
            image_path = example['image_path']
            # In case the image is not found
            attempts = 0
            max_attempts = 5
            while not os.path.exists(image_path):
                print(f"Warning: Image {image_path} not found, randomly selecting another image")
                new_index = random.randint(0, len(self.list_data_dict)-1)
                example = self.list_data_dict[new_index]
                image_path = os.path.join(image_root, example['image'])
                attempts += 1
                if attempts==5:
                    break
            try:
                image = Image.open(image_path).convert("RGB")
            except:
                print('--------------- No image found....... ---------------')
                pass
        else:
            image = None
        return {
            'image': image,
            'image_path': image_path,
            'resized_height': example['resized_height'],
            'resized_width': example['resized_width'],
            'problem': example['instruction'],
            'solution': example['abs_box'],
            'prompt': make_conversation_image(example)['prompt'],
        }

def format_reward(completions, **kwargs):
    contents = [completion[0]["content"].split('assistant\n')[-1] for completion in completions]
    pattern = re.compile(r'^<point>(.*?)</point><confidence>(0\.\d{1,3}|1\.0)</confidence>$')
    rewards = [1.0 if re.fullmatch(pattern, content) else 0.0 for content in contents]

    return rewards

def accuracy_reward(completions, solution, **kwargs):

    def get_point_reward(point, bbox):
        center_x, center_y = point
        x1, y1, x2, y2 = bbox
        if x1 < center_x < x2 and y1 < center_y < y2:
            return 1.0
        else:
            return 0.0

    contents = [completion[0]["content"].split('assistant\n')[-1] for completion in completions]
    rewards = []
    pattern = re.compile(r'^<point>(.*?)</point><confidence>(0\.\d{1,3}|1\.0)</confidence>$')
    for content, sol in zip(contents, solution):
        reward = 0.0
        # if dist.get_rank() == 0:
        #     import pdb; pdb.set_trace()
        if re.fullmatch(pattern, content):
            try:
                match = re.search(pattern, content)
                point = eval(match.group(1))
                reward = get_point_reward(point, sol)
            except:
                pass
        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path, "a") as f:
                f.write(f"\n---------------------------------------------------- RANK: {0}, Coverage reward: {reward} ----------------------------------------------------\n")
                f.write(f"Image Path: \n{kwargs.get('image_path', ['N/A'])[0]}\n")
                # f.write(f"\nInstruction: \n{kwargs.get('prompt', ['N/A'])[0]}\n")
                f.write(f"Problem: \n{kwargs.get('problem', ['N/A'])[0]}\n")
                f.write(f"Content: \n{content}\n")
                f.write(f"\nSolution: \n{sol}\n")

    return rewards

def confidence_reward(completions, solution, **kwargs):

    def get_gaussian_confidence(point, gt_bbox):
        alpha = 0.25

        pred_center_x, pred_center_y = point
        gt_x1, gt_y1, gt_x2, gt_y2 = gt_bbox
        
        gt_center_x = (gt_x1 + gt_x2) / 2
        gt_center_y = (gt_y1 + gt_y2) / 2
        gt_width = gt_x2 - gt_x1
        gt_height = gt_y2 - gt_y1
        
        sigma_x = alpha * gt_width
        sigma_y = alpha * gt_height

        x_term = (pred_center_x - gt_center_x)**2 / (sigma_x**2)
        y_term = (pred_center_y - gt_center_y)**2 / (sigma_y**2)
        exponent = -0.5 * (x_term + y_term)
        confidence = math.exp(exponent)
        confidence = round(confidence, 3)

        return confidence


    contents = [completion[0]["content"].split('assistant\n')[-1] for completion in completions]
    rewards = []
    pattern = re.compile(r'^<point>(.*?)</point><confidence>(0\.\d{1,3}|1\.0)</confidence>$')
    for content, sol in zip(contents, solution):
        reward = 0.0
        if re.fullmatch(pattern, content):
            try:
                match = re.search(pattern, content)
                point = eval(match.group(1))
                confidence = float(match.group(2))
                if not math.isnan(confidence) and 0. <= confidence <= 1.:
                    if sol[0] < point[0] < sol[2] and sol[1] < point[1] < sol[3]:  # prediction is correct: the higher confidence reward, the closer to the fitted guassian distribution
                        reward = 1 - (confidence - get_gaussian_confidence(point, sol))**2
                    else:  # prediction is error: the higher penalize, the higher confidence 
                        reward = 1 - (confidence)**2
            except:
                pass
        reward += 1e-4  # Fix training bugs caused by numerical instability
        rewards.append(reward)

    return rewards


def object_to_dict(obj):
    """
    Convert class instance attributes to dictionary.
    """
    return {key: value for key, value in obj.__dict__.items()}

def write_configs_to_txt(filename, *configs):
    """
    Write multiple configuration dictionaries to txt file.
    
    Parameters:
    - filename: Output filename.
    - configs: Multiple configuration dictionaries.
    """
    with open(filename, 'a', encoding='utf-8') as f:
        for i, config in enumerate(configs):
            # Write title for each configuration
            if i == 0:
                f.write("=== GRPOScriptArguments ===\n")
            elif i == 1:
                f.write("\n=== GRPOConfig ===\n")
            elif i == 2:
                f.write("\n=== ModelConfig ===\n")
            
            # Write configuration content
            for key, value in config.items():
                f.write(f"{key}: {value}\n")

reward_funcs_registry = {
    "format": format_reward,
    "accuracy": accuracy_reward,
    "confidence": confidence_reward
}

def get_vlm_module(model_name_or_path):
    if "qwen" in model_name_or_path.lower():
        return Qwen2VLModule
    elif "internvl" in model_name_or_path.lower():
        return InvernVLModule
    elif "mimo" in model_name_or_path.lower():
        return Qwen2VLModule
    else:
        raise ValueError(f"Unsupported model: {model_name_or_path}")


def main(script_args, training_args, model_args):
    # Load the VLM module
    vlm_module_cls = get_vlm_module(model_args.model_name_or_path)
    print("using vlm module:", vlm_module_cls.__name__)

    # dist.init_process_group(backend="nccl")
    # import rpdb; rpdb.set_trace(port=4444+int(dist.get_rank()))
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    print("reward_funcs:", reward_funcs)
    print(script_args.max_pixels, script_args.min_pixels)

    # Load the dataset
    
    dataset = LazySupervisedDataset(script_args.dataset_name, script_args)
    trainer_cls = VLMGRPOTrainer
    # Initialize the GRPO trainer
    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        vlm_module=vlm_module_cls(),
        train_dataset=dataset,
        eval_dataset=None,
        peft_config=get_peft_config(model_args),
        freeze_vision_modules=model_args.freeze_vision_modules,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        max_anyres_num=script_args.max_anyres_num,
        torch_dtype=model_args.torch_dtype,
    )
    trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, GRPOModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    if os.getenv("DEBUG_MODE") == "true":
        log_path = os.getenv("LOG_PATH")
        if dist.get_rank()==0:
            write_configs_to_txt(log_path, object_to_dict(script_args), object_to_dict(training_args), object_to_dict(model_args))

    main(script_args, training_args, model_args)
