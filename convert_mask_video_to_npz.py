import cv2
import numpy as np
import os
import argparse
from pathlib import Path

def convert_mask_video_to_npz(video_path, output_path=None, mask_threshold=128):
    """
    MP4 형태의 마스크 비디오를 all_masks.npz 형태로 변환
    
    Args:
        video_path (str): 입력 마스크 비디오 경로
        output_path (str): 출력 npz 파일 경로 (None이면 자동 생성)
        mask_threshold (int): 마스크 이진화 임계값 (기본값: 128)
    
    Returns:
        str: 저장된 npz 파일 경로
    """
    
    # 비디오 로드
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
    
    # 비디오 정보 확인
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"비디오 정보:")
    print(f"  - 해상도: {width}x{height}")
    print(f"  - 프레임 수: {frame_count}")
    print(f"  - FPS: {fps}")
    
    # 프레임들을 저장할 리스트
    frames = []
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # BGR을 그레이스케일로 변환
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 마스크 이진화 (임계값 적용)
        binary_mask = (gray_frame > mask_threshold).astype(np.uint8)
        
        frames.append(binary_mask)
        frame_idx += 1
        
        if frame_idx % 10 == 0:
            print(f"프레임 처리 중: {frame_idx}/{frame_count}")
    
    cap.release()
    
    # numpy 배열로 변환: (n_frames, height, width)
    all_masks = np.array(frames)
    
    print(f"변환된 마스크 shape: {all_masks.shape}")
    print(f"마스크 값 범위: {all_masks.min()} ~ {all_masks.max()}")
    
    # 출력 경로 설정
    if output_path is None:
        video_name = Path(video_path).stem
        output_path = f"{video_name}_all_masks.npz"
    
    # npz 파일로 저장
    np.savez(output_path, arr_0=all_masks)
    
    print(f"마스크가 저장되었습니다: {output_path}")
    
    # 검증: 저장된 파일 확인
    loaded_masks = np.load(output_path)["arr_0"]
    print(f"저장된 마스크 shape: {loaded_masks.shape}")
    
    return output_path

def batch_convert_mask_videos(input_dir, output_dir=None, mask_threshold=128):
    """
    디렉토리 내의 모든 마스크 비디오를 일괄 변환
    
    Args:
        input_dir (str): 입력 비디오 디렉토리
        output_dir (str): 출력 디렉토리 (None이면 입력 디렉토리와 동일)
        mask_threshold (int): 마스크 이진화 임계값
    """
    
    input_path = Path(input_dir)
    if output_dir is None:
        output_path = input_path
    else:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
    
    # MP4 파일 찾기
    video_files = list(input_path.glob("*.mp4"))
    
    if not video_files:
        print(f"MP4 파일을 찾을 수 없습니다: {input_dir}")
        return
    
    print(f"총 {len(video_files)}개의 비디오 파일을 찾았습니다.")
    
    for video_file in video_files:
        print(f"\n처리 중: {video_file.name}")
        
        try:
            output_file = output_path / f"{video_file.stem}_all_masks.npz"
            convert_mask_video_to_npz(
                str(video_file), 
                str(output_file), 
                mask_threshold
            )
        except Exception as e:
            print(f"오류 발생: {video_file.name} - {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="마스크 비디오를 npz 파일로 변환")
    parser.add_argument("--video_path", type=str, required=True, help="입력 마스크 비디오 경로")
    parser.add_argument("--output_path", type=str, default=None, help="출력 npz 파일 경로 (선택사항)")
    parser.add_argument("--mask_threshold", type=int, default=128, help="마스크 이진화 임계값 (0-255, 기본값: 128)")
    parser.add_argument("--batch_mode", action="store_true", help="일괄 변환 모드 (디렉토리 내 모든 mp4 파일 처리)")
    
    args = parser.parse_args()
    
    if args.batch_mode:
        # 일괄 변환 모드
        print("=== 일괄 변환 모드 ===")
        batch_convert_mask_videos(
            input_dir=args.video_path,
            output_dir=args.output_path,
            mask_threshold=args.mask_threshold
        )
    else:
        # 단일 파일 변환 모드
        print("=== 단일 파일 변환 ===")
        
        if not os.path.exists(args.video_path):
            print(f"오류: 비디오 파일을 찾을 수 없습니다: {args.video_path}")
            exit(1)
        
        try:
            output_path = convert_mask_video_to_npz(
                video_path=args.video_path,
                output_path=args.output_path,
                mask_threshold=args.mask_threshold
            )
            print(f"\n변환 완료! 출력 파일: {output_path}")
        except Exception as e:
            print(f"오류 발생: {e}")
            exit(1)