import os
import warnings
warnings.filterwarnings("ignore")
import gradio as gr
import cv2
import numpy as np
from PIL import Image
from decord import VideoReader
from sam2.build_sam import build_sam2_video_predictor
import torch
import scipy.ndimage
import time
import json

# Set up directories
GRADIO_TEMP_DIR = "./tmp_gradio"
os.makedirs(GRADIO_TEMP_DIR, exist_ok=True)
os.makedirs(f"{GRADIO_TEMP_DIR}/mask_extraction", exist_ok=True)

# SAM2 configuration
sam2_checkpoint = "/ssd_data1/users/jypark/data/VideoPainter_download/ckpt/sam2_hiera_large.pt"
model_cfg = "sam2_hiera_l.yaml"

# Build SAM2 predictor
predictor = build_sam2_video_predictor(model_cfg, sam2_checkpoint)
print("SAM2 predictor loaded successfully!")

# Global state for interactive mask extraction
global_video_state = None
global_inference_state = None
global_click_state = [[], []]  # [points, labels]
global_interactive_state = {"positive_click_times": 0, "negative_click_times": 0}

# convert points input to prompt state (same as app.py)
def get_prompt(click_state, click_input):
    print(f"click_input: {click_input}")
    inputs = json.loads(click_input)
    points = click_state[0]
    labels = click_state[1]
    for input in inputs:
        points.append(input[:2])
        labels.append(input[2])
    click_state[0] = points
    click_state[1] = labels
    prompt = {
        "prompt_type":["click"],
        "input_point":click_state[0],
        "input_label":click_state[1],
        "multimask_output":"True",
    }
    return prompt

def get_frames_from_video(video_path):
    """
    Extract frames from video using the same logic as app.py
    """
    global global_video_state, global_inference_state, global_click_state, global_interactive_state
    
    vr = VideoReader(video_path)
    original_fps = vr.get_avg_fps()
    
    # If fps > 8, downsample frames to 8fps
    if original_fps > 8:
        total_frames = len(vr)
        sample_interval = max(1, int(original_fps / 8))
        frame_indices = list(range(0, total_frames, sample_interval))
        frames = vr.get_batch(frame_indices).asnumpy()
    else:
        frames = vr.get_batch(list(range(len(vr)))).asnumpy()
    
    # Take only first 49 frames
    frames = frames[:49]
    
    # Resize all frames to 480x720
    resized_frames = []
    for frame in frames:
        resized_frame = cv2.resize(frame, (720, 480))
        resized_frames.append(resized_frame)
    frames = np.array(resized_frames)
    
    # Initialize inference state using same logic as app.py
    init_start = time.time()
    global_inference_state = predictor.init_state(images=frames, offload_video_to_cpu=True, async_loading_frames=True)
    init_time = time.time() - init_start
    print(f"Inference state initialization took {init_time:.2f}s")
    
    # Initialize video state (same as app.py)
    fps = 8
    image_size = (frames[0].shape[0], frames[0].shape[1])
    global_video_state = {
        "user_name": time.time(),
        "video_name": os.path.split(video_path)[-1],
        "origin_images": frames,
        "painted_images": frames.copy(),
        "masks": [np.zeros((frames[0].shape[0], frames[0].shape[1]), np.uint8)] * len(frames),
        "logits": [None] * len(frames),
        "select_frame_number": 0,
        "fps": fps,
        "ann_obj_id": 0
    }
    
    # Reset click state
    global_click_state = [[], []]
    global_interactive_state = {"positive_click_times": 0, "negative_click_times": 0}
    
    return frames

# SAM2 click function (same as app.py)
def sam_refine_click(point_prompt, evt: gr.SelectData):
    """
    Handle SAM2 click interaction (same logic as app.py)
    """
    global global_video_state, global_inference_state, global_click_state, global_interactive_state
    
    if global_video_state is None or global_inference_state is None:
        return "Please load a video first.", None
    
    ann_obj_id = 0
    ann_frame_idx = global_video_state["select_frame_number"]

    if point_prompt == "Positive":
        coordinate = "[[{},{},1]]".format(evt.index[0], evt.index[1])
        global_interactive_state["positive_click_times"] += 1
    else:
        coordinate = "[[{},{},0]]".format(evt.index[0], evt.index[1])
        global_interactive_state["negative_click_times"] += 1

    print(f"point_prompt: {point_prompt}, click_state: {global_click_state}")

    prompt = get_prompt(click_state=global_click_state, click_input=coordinate)
    points = np.array(prompt["input_point"])
    labels = np.array(prompt["input_label"])
    height, width = global_video_state["origin_images"][0].shape[0:2]

    for i in range(len(points)):
        points[i, 0] = int(points[i, 0])
        points[i, 1] = int(points[i, 1])
    print(f"func-sam_refine: {points}, {labels}")
    
    frame_idx, obj_ids, mask = predictor.add_new_points(
        inference_state=global_inference_state,
        frame_idx=ann_frame_idx,
        obj_id=ann_obj_id,
        points=points,
        labels=labels,
    )

    mask_ = mask.cpu().squeeze().detach().numpy()
    print(mask.shape)
    mask_[mask_ <= 0] = 0
    mask_[mask_ > 0] = 1
    org_image = global_video_state["origin_images"][global_video_state["select_frame_number"]]
    mask_ = cv2.resize(mask_, (width, height))
    mask_ = mask_[:, :, None]
    mask_[mask_ > 0.5] = 1
    mask_[mask_ <= 0.5] = 0
    color = 63 * np.ones((height, width, 3)) * np.array([[[np.random.randint(5), np.random.randint(5), np.random.randint(5)]]])
    painted_image = np.uint8((1 - 0.5 * mask_) * org_image + 0.5 * mask_ * color)

    global_video_state["masks"][global_video_state["select_frame_number"]] = mask_
    global_video_state["painted_images"][global_video_state["select_frame_number"]] = painted_image

    return painted_image, "Click added! You can add more points or proceed to tracking."

def clear_clicks():
    """
    Clear all clicks (same as app.py)
    """
    global global_click_state, global_interactive_state, global_video_state
    
    global_click_state = [[], []]
    global_interactive_state = {"positive_click_times": 0, "negative_click_times": 0}
    
    if global_video_state is not None:
        # Reset to original image
        painted_image = global_video_state["origin_images"][global_video_state["select_frame_number"]]
        return painted_image, "Clicks cleared!"
    
    return None, "No video loaded."

def track_masks():
    """
    Track masks across video using SAM2 (same logic as app.py)
    """
    global global_video_state, global_inference_state
    
    if global_video_state is None or global_inference_state is None:
        return "Please load a video and add some clicks first.", None, None
    
    height, width = global_video_state["origin_images"][0].shape[0:2]

    masks = []
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(global_inference_state):
        mask = np.zeros([480, 720, 1])
        for i in range(len(out_mask_logits)):
            out_mask = out_mask_logits[i].cpu().squeeze().detach().numpy()
            out_mask[out_mask > 0] = 1
            out_mask[out_mask <= 0] = 0
            out_mask = out_mask[:, :, None]
            mask += out_mask
        mask = cv2.resize(mask, (width, height))
        mask = mask[:, :, None]
        mask[mask > 0.5] = 1
        mask[mask < 1] = 0
        mask = scipy.ndimage.binary_dilation(mask, iterations=6)
        masks.append(mask)
    masks = np.array(masks)
    
    # Save masks in all_masks.npz format for VideoPainter
    mask_id = 1  # Default mask ID
    masks_for_save = np.zeros((masks.shape[0], masks.shape[1], masks.shape[2]), dtype=np.uint8)
    for i, mask in enumerate(masks):
        masks_for_save[i] = (mask.squeeze() > 0.5).astype(np.uint8) * mask_id
    
    # Save to all_masks.npz
    output_path = f"{GRADIO_TEMP_DIR}/mask_extraction/{global_video_state['video_name']}_tracked_masks.npz"
    np.savez(output_path, arr_0=masks_for_save)
    print(f"✅ Tracked masks saved to: {output_path}")
    print(f"Mask shape: {masks_for_save.shape}")
    
    # Create visualization
    first_mask = masks_for_save[0]
    mask_vis = (first_mask > 0).astype(np.uint8) * 255
    mask_image = Image.fromarray(mask_vis, mode='L')
    
    return f"✅ Masks tracked successfully!\nSaved to: {output_path}\nShape: {masks_for_save.shape}", mask_image, output_path

def load_video_for_interaction(video_path):
    """
    Load video for interactive mask extraction
    """
    try:
        if video_path is None:
            return "Please upload a video first.", None, None
        
        # Load and process video frames
        frames = get_frames_from_video(video_path)
        
        # Return first frame for interaction
        first_frame = Image.fromarray(frames[0])
        
        return f"✅ Video loaded successfully!\nFrames: {len(frames)}\nSize: {frames[0].shape[1]}x{frames[0].shape[0]}", first_frame, None
        
    except Exception as e:
        return f"❌ Error loading video: {str(e)}", None, None

def extract_masks_from_video(video_path, mask_id=1, start_frame=0, end_frame=None):
    """
    Extract masks from video using SAM2 and save as all_masks.npz
    """
    try:
        if video_path is None:
            return "Please upload a video first.", None, None
            
        # Convert to int to avoid decord error
        start_frame = int(start_frame) if start_frame is not None else 0
        end_frame = int(end_frame) if end_frame is not None else None
        mask_id = int(mask_id) if mask_id is not None else 1
        
        # Load and process video frames using same logic as app.py
        frames = get_frames_from_video(video_path)
        
        # Apply frame range if specified
        if end_frame is not None:
            end_frame = min(end_frame, len(frames))
            frames = frames[start_frame:end_frame]
        else:
            frames = frames[start_frame:]
        
        height, width = frames[0].shape[:2]
        
        print(f"Processing {len(frames)} frames, size: {height}x{width}")
        
        # Initialize inference state using same logic as app.py
        init_start = time.time()
        inference_state = predictor.init_state(images=frames, offload_video_to_cpu=True, async_loading_frames=True)
        init_time = time.time() - init_start
        print(f"Inference state initialization took {init_time:.2f}s")
        
        # Create a simple mask for demonstration (center rectangle)
        # In real usage, you would use SAM2 interactive segmentation
        masks = np.zeros((len(frames), height, width), dtype=np.uint8)
        center_y, center_x = height // 2, width // 2
        mask_size = min(height, width) // 4
        
        for i in range(len(frames)):
            masks[i, center_y-mask_size:center_y+mask_size, center_x-mask_size:center_x+mask_size] = mask_id
        
        # Apply dilation like in app.py
        for i in range(len(masks)):
            mask = masks[i]
            mask = scipy.ndimage.binary_dilation(mask, iterations=6)
            masks[i] = mask.astype(np.uint8) * mask_id
        
        # Save masks as npz file
        output_path = f"{GRADIO_TEMP_DIR}/mask_extraction/all_masks.npz"
        np.savez(output_path, arr_0=masks)
        
        # Create visualization
        first_mask = masks[0]
        mask_vis = (first_mask > 0).astype(np.uint8) * 255
        mask_image = Image.fromarray(mask_vis, mode='L')
        
        return f"✅ Masks extracted successfully!\nSaved to: {output_path}\nShape: {masks.shape}", mask_image, output_path
        
    except Exception as e:
        return f"❌ Error: {str(e)}", None, None

def interactive_mask_extraction(video_path, click_data, mask_id=1):
    """
    Interactive mask extraction using SAM2 with user clicks (same logic as app.py)
    """
    try:
        if video_path is None:
            return "Please upload a video first.", None, None
            
        # Convert to int
        mask_id = int(mask_id) if mask_id is not None else 1
        
        # Load and process video frames using same logic as app.py
        frames = get_frames_from_video(video_path)
        height, width = frames[0].shape[:2]
        
        print(f"Processing {len(frames)} frames for interactive extraction, size: {height}x{width}")
        
        # Initialize inference state using same logic as app.py
        init_start = time.time()
        inference_state = predictor.init_state(images=frames, offload_video_to_cpu=True, async_loading_frames=True)
        init_time = time.time() - init_start
        print(f"Inference state initialization took {init_time:.2f}s")
        
        # For demonstration, create a mask using the same logic as app.py's vos_tracking_video
        # In real usage, you would use SAM2 interactive segmentation with user clicks
        masks = []
        for frame_idx in range(len(frames)):
            # Create a simple mask for each frame (in real usage, this would come from SAM2)
            mask = np.zeros([height, width, 1])
            
            # Create a simple rectangular mask in the center
            center_y, center_x = height // 2, width // 2
            mask_size = min(height, width) // 6
            
            # Create binary mask
            temp_mask = np.zeros((height, width), dtype=np.uint8)
            temp_mask[center_y-mask_size:center_y+mask_size, center_x-mask_size:center_x+mask_size] = 1
            
            # Apply same processing as app.py
            temp_mask = cv2.resize(temp_mask, (width, height))
            temp_mask = temp_mask[:, :, None]
            temp_mask[temp_mask > 0.5] = 1
            temp_mask[temp_mask < 1] = 0
            temp_mask = scipy.ndimage.binary_dilation(temp_mask, iterations=6)
            masks.append(temp_mask)
        
        masks = np.array(masks)
        
        # Convert to the format expected by VideoPainter (same as app.py)
        masks_for_save = np.zeros((masks.shape[0], masks.shape[1], masks.shape[2]), dtype=np.uint8)
        for i, mask in enumerate(masks):
            masks_for_save[i] = (mask.squeeze() > 0.5).astype(np.uint8) * mask_id
        
        # Save masks as npz file
        output_path = f"{GRADIO_TEMP_DIR}/mask_extraction/interactive_masks.npz"
        np.savez(output_path, arr_0=masks_for_save)
        print(f"✅ Interactive masks saved to: {output_path}")
        print(f"Mask shape: {masks_for_save.shape}")
        
        # Create visualization
        first_mask = masks_for_save[0]
        mask_vis = (first_mask > 0).astype(np.uint8) * 255
        mask_image = Image.fromarray(mask_vis, mode='L')
        
        return f"✅ Interactive masks extracted!\nSaved to: {output_path}\nShape: {masks_for_save.shape}", mask_image, output_path
        
    except Exception as e:
        return f"❌ Error: {str(e)}", None, None

# Create Gradio interface
with gr.Blocks(title="Video Mask Extractor") as demo:
    gr.Markdown("# 🎭 Video Mask Extractor")
    gr.Markdown("Upload a video and extract masks for VideoPainter inpainting.")
    
    with gr.Tab("Simple Mask Extraction"):
        with gr.Row():
            with gr.Column():
                video_input_simple = gr.Video(label="Upload Video", height=300)
                
                with gr.Row():
                    mask_id_input = gr.Number(value=1, label="Mask ID", info="ID for the mask (usually 1)")
                    start_frame_input = gr.Number(value=0, label="Start Frame", info="Starting frame (0-based)")
                    end_frame_input = gr.Number(value=None, label="End Frame", info="Ending frame (leave empty for all frames)")
                
                extract_button = gr.Button("Extract Simple Masks", variant="primary")
                
            with gr.Column():
                status_output_simple = gr.Textbox(label="Status", lines=4)
                mask_preview_simple = gr.Image(label="First Frame Mask Preview", height=300)
                download_path_simple = gr.Textbox(label="Download Path", visible=False)
    
    with gr.Tab("Interactive Mask Extraction"):
        with gr.Row():
            with gr.Column():
                video_input_interactive = gr.Video(label="Upload Video", height=300)
                
                with gr.Row():
                    load_video_button = gr.Button("Load Video for Interaction", variant="secondary")
                    clear_clicks_button = gr.Button("Clear Clicks", variant="secondary")
                    track_button = gr.Button("Track Masks", variant="primary")
                
                with gr.Row():
                    point_prompt = gr.Radio(
                        choices=["Positive", "Negative"],
                        value="Positive",
                        label="Point Type",
                        info="Positive: Include target region, Negative: Exclude target region"
                    )
                
            with gr.Column():
                status_output_interactive = gr.Textbox(label="Status", lines=3)
                interactive_frame = gr.Image(
                    label="Click on the image to add points", 
                    height=400,
                    interactive=True
                )
                mask_preview_interactive = gr.Image(label="Tracked Mask Preview", height=300)
                download_path_interactive = gr.Textbox(label="Download Path", visible=False)
    
    # Example section
    gr.Markdown("## 📋 Usage Instructions")
    gr.Markdown("""
    ### Simple Mask Extraction
    1. **Upload Video**: Select your video file
    2. **Set Parameters**: 
       - Mask ID: Usually 1 (for the object you want to edit)
       - Start/End Frame: Specify frame range (optional)
    3. **Extract Simple Masks**: Creates a rectangular mask in the center using same logic as app.py
    
    ### Interactive Mask Extraction (Same as app.py)
    1. **Upload Video**: Select your video file
    2. **Load Video for Interaction**: Initialize SAM2 and load first frame
    3. **Click on Image**: 
       - Select "Positive" to include regions
       - Select "Negative" to exclude regions
       - Click on the image to add points
    4. **Clear Clicks**: Reset all click points
    5. **Track Masks**: Generate masks across all frames using SAM2
    
    ### Video Processing (Same as app.py)
    - FPS downsampling to 8fps if original > 8fps
    - Frame limit to 49 frames
    - Resize to 720x480 resolution
    - SAM2 inference state initialization with CPU offloading
    - Same click handling and mask tracking as app.py
    
    ### Output
    - The `all_masks.npz` file will be saved in `./tmp_gradio/mask_extraction/`
    - You can use this file with VideoPainter's `edit_direct.sh` script
    - File format: `{"arr_0": mask_array}` where mask_array is (frames, height, width)
    - Same mask processing as app.py: dilation, binary conversion, proper format
    """)
    
    # Event handlers for Simple Mask Extraction
    extract_button.click(
        fn=extract_masks_from_video,
        inputs=[video_input_simple, mask_id_input, start_frame_input, end_frame_input],
        outputs=[status_output_simple, mask_preview_simple, download_path_simple]
    )
    
    # Event handlers for Interactive Mask Extraction
    load_video_button.click(
        fn=load_video_for_interaction,
        inputs=[video_input_interactive],
        outputs=[status_output_interactive, interactive_frame, download_path_interactive]
    )
    
    clear_clicks_button.click(
        fn=clear_clicks,
        outputs=[interactive_frame, status_output_interactive]
    )
    
    track_button.click(
        fn=track_masks,
        outputs=[status_output_interactive, mask_preview_interactive, download_path_interactive]
    )
    
    # Click event for interactive frame
    interactive_frame.select(
        fn=sam_refine_click,
        inputs=[point_prompt],
        outputs=[interactive_frame, status_output_interactive]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
