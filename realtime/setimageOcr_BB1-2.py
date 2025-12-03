#지정된 이미지에서 제일 큰 글씨만 OCR(약이름)
 
# 필요한 라이브러리 임포트
# pip install paddlepaddle paddleocr opencv-python
from paddleocr import PaddleOCR
import cv2
import numpy as np
import os
import logging

class LargestTextDetector:
    def __init__(self, lang='korean'):
        """
        OCR 모델 초기화
        """
        # 로깅 레벨 조정
        logging.getLogger("ppocr").setLevel(logging.WARNING)

        print(f"[정보] {lang} 모델을 로드하는 중입니다...")
        
        # use_textline_orientation=True 사용 (최신 버전 대응)
        self.ocr = PaddleOCR(use_textline_orientation=True, lang=lang)

    def calculate_box_area(self, box):
        """
        텍스트 바운딩 박스의 면적 계산
        """
        try:
            box = np.array(box).astype(np.int32)
            area = cv2.contourArea(box)
            return area
        except Exception as e:
            print(f"[경고] 박스 면적 계산 중 오류: {e}")
            return 0

    def detect(self, img_path):
        """
        이미지에서 가장 큰 텍스트를 찾아냅니다. (구조 유연성 강화)
        """
        if not os.path.exists(img_path):
            print(f"[에러] 이미지 파일을 찾을 수 없습니다: {img_path}")
            return

        print(f"[정보] OCR 분석 시작: {img_path}")
        
        image = cv2.imread(img_path)
        if image is None:
            print("[에러] 이미지를 불러올 수 없습니다.")
            return

        # OCR 실행
        result = self.ocr.ocr(img_path) # cls 제거

        # 결과 유효성 검사
        if not result or result[0] is None:
            print("[결과] 텍스트가 감지되지 않았습니다.")
            return

        text_lines = result[0]
        
        # [디버깅] 첫 번째 결과의 구조 확인 (실행 시 로그에서 확인 가능)
        if len(text_lines) > 0:
            print(f"[디버그] 데이터 샘플: {text_lines[0]}")

        largest_area = 0
        largest_text_info = None
        largest_box = None

        # 감지된 모든 텍스트를 순회
        for line in text_lines:
            # line 구조 예상: [ [[x,y]...], ("텍스트", 점수) ] 또는 [ [[x,y]...], "텍스트" ]
            try:
                box = line[0]
                content = line[1]

                # [수정 포인트] content 타입에 따른 유연한 처리
                text = ""
                score = 0.0

                if isinstance(content, tuple) or isinstance(content, list):
                    # ("텍스트", 0.99) 또는 ["텍스트", 0.99] 형태
                    if len(content) >= 1:
                        text = content[0]
                    if len(content) >= 2:
                        score = content[1]
                elif isinstance(content, str):
                    # "텍스트" 문자열만 있는 경우 (점수 없음)
                    text = content
                    score = 0.0 # 점수 없음
                else:
                    # 기타 경우
                    text = str(content)

                current_area = self.calculate_box_area(box)

                # 가장 큰 영역 갱신
                if current_area > largest_area:
                    largest_area = current_area
                    largest_text_info = (text, score)
                    largest_box = box
            
            except Exception as e:
                print(f"[경고] 라인 처리 중 오류 발생 (무시함): {e}, 데이터: {line}")
                continue

        # 결과 출력 및 시각화
        if largest_text_info:
            print("=" * 50)
            print(f"[발견] 가장 큰 텍스트: \"{largest_text_info[0]}\"")
            print(f"[면적] {largest_area:.1f} 픽셀")
            if largest_text_info[1] > 0:
                print(f"[신뢰도] {largest_text_info[1]:.4f}")
            print("=" * 50)

            self.visualize_result(image, largest_box, largest_text_info[0])
        else:
            print("[결과] 유효한 텍스트를 찾지 못했습니다.")

    def visualize_result(self, image, box, text):
        """
        결과 시각화
        """
        box = np.array(box).astype(np.int32)
        cv2.polylines(image, [box], isClosed=True, color=(0, 0, 255), thickness=3)

        x, y = box[0]
        cv2.putText(image, "Largest Text", (int(x), int(y)-10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        output_path = 'result_largest_text.jpg'
        cv2.imwrite(output_path, image)
        print(f"[저장] 결과 이미지가 저장되었습니다: {output_path}")

if __name__ == "__main__":
    target_image = "/home/intel/Documents/medibuddy/OCR/phar.jpeg" 
    
    if os.path.exists(target_image):
        detector = LargestTextDetector(lang='korean')
        detector.detect(target_image)
    else:
        print(f"[에러] 파일을 찾을 수 없습니다: {target_image}")