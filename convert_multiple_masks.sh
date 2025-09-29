#!/bin/bash

# 여러 마스크 비디오를 각각 npz로 변환하는 스크립트

# ===== 설정 부분 =====
# 씬 이름
scene="coffee_martini"
camnum="cam01"

# 마스크 비디오들이 있는 디렉토리
MASK_DIR="/working/style-transfer/VideoPainter/data/${scene}/${camnum}"

# 마스크 이진화 임계값 (0-255, 기본값: 128)
MASK_THRESHOLD=128

# ===== 실행 부분 =====
echo "=== 여러 마스크 비디오를 npz로 변환 ==="
echo "마스크 디렉토리: $MASK_DIR"
echo "임계값: $MASK_THRESHOLD"
echo ""

# 디렉토리 존재 확인
if [ ! -d "$MASK_DIR" ]; then
    echo "오류: 마스크 디렉토리를 찾을 수 없습니다: $MASK_DIR"
    exit 1
fi

# mask_로 시작하는 mp4 파일들 찾기
mask_videos=($(find "$MASK_DIR" -name "mask_${scene}_${camnum}_*.mp4" -type f))

if [ ${#mask_videos[@]} -eq 0 ]; then
    echo "오류: mask_*.mp4 파일을 찾을 수 없습니다."
    exit 1
fi

echo "발견된 마스크 비디오:"
for video in "${mask_videos[@]}"; do
    echo "  - $(basename "$video")"
done
echo ""

# 각 마스크 비디오를 npz로 변환
success_count=0
total_count=${#mask_videos[@]}

for mask_video in "${mask_videos[@]}"; do
    video_name=$(basename "$mask_video" .mp4)
    output_npz="${MASK_DIR}/${video_name}.npz"
    
    echo "변환 중: $(basename "$mask_video") -> $(basename "$output_npz")"
    
    # Python 스크립트 실행
    if python3 convert_mask_video_to_npz.py \
        --video_path "$mask_video" \
        --output_path "$output_npz" \
        --mask_threshold $MASK_THRESHOLD; then
        echo "  ✓ 성공"
        ((success_count++))
    else
        echo "  ✗ 실패"
    fi
    echo ""
done

echo "=== 변환 완료 ==="
echo "성공: $success_count/$total_count"
echo ""

# 결과 파일들 확인
echo "생성된 npz 파일들:"
npz_files=($(find "$MASK_DIR" -name "mask_${scene}_${camnum}_*.npz" -type f))
for npz_file in "${npz_files[@]}"; do
    echo "  - $(basename "$npz_file")"
done
