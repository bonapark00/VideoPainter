#!/bin/bash

# 마스크 비디오를 npz로 변환하는 스크립트

# ===== 설정 부분 =====
# 마스크 비디오 경로 (여기를 수정하세요)

scene="bear"
object="bear_720x480"

MASK_VIDEO_PATH="/working/style-transfer/VideoPainter/data/${scene}/mask_${object}.mp4"

# 출력 npz 파일 경로 (선택사항 - 비워두면 자동 생성)
OUTPUT_NPZ_PATH="/working/style-transfer/VideoPainter/data/${scene}/all_masks_${object}.npz"

# 마스크 이진화 임계값 (0-255, 기본값: 128)
MASK_THRESHOLD=128

# ===== 실행 부분 =====
echo "=== 마스크 비디오를 npz로 변환 ==="
echo "입력 비디오: $MASK_VIDEO_PATH"
echo "출력 npz: $OUTPUT_NPZ_PATH"
echo "임계값: $MASK_THRESHOLD"
echo ""

# 입력 파일 존재 확인
if [ ! -f "$MASK_VIDEO_PATH" ]; then
    echo "오류: 마스크 비디오 파일을 찾을 수 없습니다: $MASK_VIDEO_PATH"
    exit 1
fi

# Python 스크립트 실행 (명령행 인수 사용)
python3 convert_mask_video_to_npz.py \
    --video_path "$MASK_VIDEO_PATH" \
    --output_path "$OUTPUT_NPZ_PATH" \
    --mask_threshold $MASK_THRESHOLD

echo ""
echo "=== 변환 완료 ==="
