import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont

# PaddleOCR 객체 생성
ocr = PaddleOCR(use_textline_orientation=True, lang='korean')

# 이미지 경로
image_path = '/home/intel/Documents/medibuddy/OCR/medicine.jpg'

# OCR 수행
result = ocr.predict(image_path)

# OpenCV로 이미지 로드
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
img_height, img_width = image.shape[:2]

# PIL Image 변환
image_pil = Image.fromarray(image)
draw = ImageDraw.Draw(image_pil)

# 폰트 설정
base_font_size = max(int(img_height * 0.02), 12)
font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
font = ImageFont.truetype(font_path, base_font_size)

# 결과 처리 (새로운 방식)
for res in result:
    # 내장 메서드로 이미지 저장
    res.save_to_img("output")
    
    # JSON으로 저장하여 구조 확인
    res.save_to_json("output")
    
    # 콘솔에 출력
    res.print()

print("결과가 output 디렉토리에 저장되었습니다.")
