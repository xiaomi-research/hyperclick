cd src/open-r1-multimodal


export DEBUG_MODE="true"
export WANDB_MODE=offline
export PYTHONPATH=src


GPU_COUNT=$(nvidia-smi --list-gpus | wc -l)


DISTRIBUTED_ARGS="
    --nproc_per_node $GPU_COUNT \
    --nnodes ${WORLD_SIZE} \
    --node_rank ${RANK} \
    --master_addr ${MASTER_ADDR} \
    --master_port ${MASTER_PORT}
"

MODEl_PATH=Qwen/Qwen2.5-VL-3B-Instruct
DATA_PATH=data_config/gui.yaml
SAVE_PATH=ckpt/hyperclick_3b
RUN_NAME=hyperclick_3b

TIMESTAMP=$(date +%Y-%m-%d-%H-%M-%S)
LOG_DIR=logs/${RUN_NAME}
mkdir -p $LOG_DIR

torchrun $DISTRIBUTED_ARGS src/open_r1/hyperclick.py \
    --deepspeed local_scripts/zero3.json \
    --output_dir ${SAVE_PATH} \
    --model_name_or_path ${MODEL_PATH} \
    --dataset_name ${DATA_PATH} \
    --max_prompt_length 12048 \
    --freeze_vision_modules false \
    --reward_funcs format accuracy confidence \
    --num_generations 8 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --logging_steps 1 \
    --bf16 \
    --torch_dtype bfloat16 \
    --data_seed 42 \
    --report_to tensorboard \
    --gradient_checkpointing true \
    --attn_implementation flash_attention_2 \
    --num_train_epochs 1 \
    --run_name $RUN_NAME \
    --save_steps 50 \
    --max_pixels 4390400 \
    --save_only_model true \
    --use_vllm true \
    --max_completion_length 128 \
    --beta 0.04  \
    --learning_rate 1e-6 $@ 2>&1 | tee "${LOG_DIR}/log_${TIMESTAMP}.log"
