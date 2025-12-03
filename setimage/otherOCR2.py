import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont

# 1. PaddleOCR 객체 생성
# use_angle_cls=True: 텍스트 방향(cls)을 자동으로 보정하겠다는 설정은 여기서 합니다.
# lang='korean': 한국어 모델 사용
ocr = PaddleOCR(use_angle_cls=True, lang='korean')

# 이미지 경로
image_path = '/home/intel/Documents/medibuddy/OCR/medicine.jpg'

# 2. [수정됨] 예측 실행
# 경고 메시지대로 predict를 사용하고, cls 인자는 제거했습니다.
# (객체 생성 시 설정한 값이 적용됩니다)
result = ocr.predict(image_path)

# OpenCV로 이미지 로드 및 RGB 변환
image = cv2.imread(image_path)
if image is None:
    raise FileNotFoundError(f"이미지 파일이 없어요: {image_path}")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 이미지 크기 및 폰트 설정
img_height, img_width = image.shape[:2]
base_font_size = max(int(img_height * 0.02), 12)

# PIL Image 변환
image_pil = Image.fromarray(image)
draw = ImageDraw.Draw(image_pil)

# 폰트 로드
font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
try:
    font = ImageFont.truetype(font_path, base_font_size)
except OSError:
    print("폰트를 못 찾아서 기본 폰트로 대체합니다 (한글 깨짐 주의)")
    font = ImageFont.load_default()

# 3. [핵심 수정] 결과 데이터 파싱 구조 변경
# result 구조가 보통 [ [좌표], (텍스트, 점수) ]의 리스트로 나옵니다.
# 만약 result가 None이면 건너뜁니다.
if result:
    # predict 결과는 리스트의 리스트 구조가 다를 수 있으므로 안전하게 처리
    # 경우에 따라 result[0]이 리스트인 경우(배치 처리)를 대비해 펴줍니다.
    ocr_result = result[0] if isinstance(result, list) and len(result) > 0 and isinstance(result[0], list) and isinstance(result[0][0], list) else result

    for line in ocr_result:
        # line 구조: [[x1,y1], [x2,y2]...], ('텍스트', 0.98)
        
        # 데이터가 올바른 형태인지 확인 (빈 데이터 방지)
        if len(line) < 2:
            continue
            
        bbox_list = line[0]        # 좌표
        text_info = line[1]        # 텍스트 정보 ('글자', 점수)
        
        # 간혹 text_info가 없는 경우 방지
        if not text_info:
            continue

        text = text_info[0]
        score = text_info[1]

        # 좌표를 numpy 배열로 변환
        bbox = np.array(bbox_list, dtype=np.int32)

        # 박스 그리기
        draw.polygon([tuple(point) for point in bbox], outline="red", width=3)

        # 텍스트 그리기
        x, y = bbox[0]
        draw.text((x, y - base_font_size - 5), text, font=font, fill=(0, 255, 0))
        
        print(f"인식: {text} (정확도: {score:.2f})")

# 결과 보여주기
try:
    image_pil.show()
except:
    pass

# 저장
image_pil.save('output_with_korean_text.jpg')
print("저장 완료: output_with_korean_text.jpg")