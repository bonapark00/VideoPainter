#!/bin/bash

export CUDA_VISIBLE_DEVICES=3

data_path="/ssd_data1/users/jypark/data/VideoPainter_download"

model_path="$data_path/ckpt/CogVideoX-5b-I2V"
num_inference_steps=50
guidance_scale=6.0
num_videos_per_prompt=1
dtype="bfloat16"

inpainting_branches=(
    $data_path/ckpt/VideoPainter/checkpoints/branch
)

id_adapter_resample_learnable_path=$data_path/ckpt/VideoPainterID/checkpoints

# lora_rank=256
lora_rank=64 # Bona changed

# Direct path specification - modify these paths according to your data
# direct_video_path="/working/style-transfer/VideoPainter/app/tmp_gradio/mask_extraction/original.mp4"
direct_video_path="/working/style-transfer/VideoPainter/data/coffee_martini/original.mp4"
# direct_mask_path="/working/style-transfer/VideoPainter/app/tmp_gradio/mask_extraction/all_masks_cap.npz"
direct_mask_path="/working/style-transfer/VideoPainter/data/coffee_martini/output_video_mask_all_masks.npz"
direct_caption="A guy with a blue cap and a blue t-shirt is holding a coffee martini and pouring it into a glass."
direct_fps=8  # 마스크가 8fps로 생성되었으므로
direct_mask_id=1
direct_start_frame=0
direct_end_frame=-1  # -1 means end of video

video_editing_instructions=(
    "Change the cap into a cowboy hat"
)

inpainting_frames=10  # 마스크 프레임 수에 맞춤 (28프레임)
down_sample_fps=8  # 마스크 fps와 동일하게
prev_clip_weight=0.0

# img_inpainting_model="$data_path/ckpt/flux_inp"
img_inpainting_model="/ssd_data1/users/jypark/data/VideoPainter_download/ckpt/flux_inp"

llm_model="gpt-4o"
# llm_model="None"

dilate_size=48

output_base_path="./edit_direct_fps${down_sample_fps}_dilate_${dilate_size}"

if [ "$llm_model" != "None" ]; then
    output_base_path="${output_base_path}_${llm_model}"
fi

if [ ! -d "$output_base_path" ]; then
    mkdir -p "$output_base_path"
fi

for inpainting_branch in "${inpainting_branches[@]}"; do
    for video_editing_instruction in "${video_editing_instructions[@]}"; do
        # Create output filename based on video name and instruction
        video_basename=$(basename "$direct_video_path" .mp4)
        output_path="${output_base_path}/${video_basename}_${inpainting_frames}_prev_clip_weight_${prev_clip_weight}_${video_editing_instruction}.mp4"
        
        python edit.py \
            --prompt "$direct_caption" \
            --model_path "$model_path" \
            --inpainting_branch "$inpainting_branch" \
            --output_path "$output_path" \
            --num_inference_steps "$num_inference_steps" \
            --guidance_scale "$guidance_scale" \
            --num_videos_per_prompt "$num_videos_per_prompt" \
            --dtype "$dtype" \
            --generate_type "i2v_inpainting" \
            --inpainting_frames "$inpainting_frames" \
            --first_frame_gt \
            --replace_gt \
            --mask_add \
            --down_sample_fps $down_sample_fps \
            --prev_clip_weight $prev_clip_weight \
            --img_inpainting_model $img_inpainting_model \
            --video_editing_instruction "$video_editing_instruction" \
            --llm_model $llm_model \
            --dilate_size $dilate_size \
            --lora_rank $lora_rank \
            --direct_video_path "$direct_video_path" \
            --direct_mask_path "$direct_mask_path" \
            --direct_caption "$direct_caption" \
            --direct_fps $direct_fps \
            --direct_mask_id $direct_mask_id \
            --direct_start_frame $direct_start_frame \
            --direct_end_frame $direct_end_frame
    done
done
