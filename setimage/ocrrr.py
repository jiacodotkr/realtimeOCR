import cv2
import numpy as np
from paddleocr import PaddleOCR
from PIL import Image, ImageDraw, ImageFont

# PaddleOCR 객체 생성 (한국어 설정)
ocr = PaddleOCR(use_angle_cls=True, lang='korean')

# 이미지 경로 설정
image_path = '/home/intel/Documents/medibuddy/OCR/medicine.jpg'

# [수정 1] predict 대신 ocr 메서드 사용 (일반적인 사용법)
# cls=True는 텍스트 방향이 뒤집혀 있어도 바로 잡아주는 옵션이에요.
result = ocr.ocr(image_path, cls=True)

# OpenCV로 이미지 로드 및 RGB 변환
image = cv2.imread(image_path)

# 이미지가 제대로 안 읽혔을 경우를 대비한 예외처리
if image is None:
    raise FileNotFoundError(f"이미지를 찾을 수 없어요: {image_path}")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 이미지 크기 가져오기
img_height, img_width = image.shape[:2]

# 동적 폰트 크기 설정 (이미지 크기의 2%를 기본 폰트 크기로 설정)
base_font_size = max(int(img_height * 0.02), 12)  # 최소 12px 보장

# PIL Image 변환
image_pil = Image.fromarray(image)
draw = ImageDraw.Draw(image_pil)

# [우분투 팁] 한글 폰트 설정
# 우분투에 나눔고딕이 깔려 있어야 해요. (없으면 터미널에: sudo apt install fonts-nanum)
font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"

try:
    font = ImageFont.truetype(font_path, base_font_size)
except OSError:
    # 폰트 파일이 없으면 기본 폰트로 대체 (하지만 한글은 깨질 거예요)
    print(f"주의: {font_path}를 찾을 수 없습니다. 기본 폰트를 사용합니다.")
    font = ImageFont.load_default()

# [수정 2] 데이터 파싱 구조 변경
# result[0]이 None이 아닌지 확인 (글자가 하나도 없는 경우 대비)
if result and result[0]:
    # result[0] 리스트를 순회 (line 하나가 [박스좌표, (텍스트, 점수)] 형태)
    for line in result[0]:
        bbox_list = line[0]        # 박스 좌표 리스트 [[x1,y1], [x2,y2], ...]
        text, score = line[1]      # 텍스트 내용과 인식 신뢰도 ('약이름', 0.99)

        # 좌표를 numpy 배열로 변환 (정수형)
        bbox = np.array(bbox_list, dtype=np.int32)

        # OpenCV로 Bounding Box 그리기 (다각형)
        # PIL draw.polygon을 써도 되지만, 요청하신 코드 흐름을 유지했어요.
        draw.polygon([tuple(point) for point in bbox], outline="red", width=3)

        # 텍스트 좌표 설정 (박스의 왼쪽 위 모서리 기준)
        x, y = bbox[0]
        
        # PIL을 사용한 한글 텍스트 출력 (초록색)
        # 글자가 박스 위로 너무 올라가서 잘리는 걸 방지하기 위해 y 위치 조정
        draw.text((x, y - base_font_size - 5), text, font=font, fill=(0, 255, 0))

        # 디버깅용 출력 (터미널에서 확인)
        print(f"인식됨: {text} (신뢰도: {score:.2f})")

# 결과 이미지 출력 (GUI 환경일 때만 창이 뜹니다)
try:
    image_pil.show()
except:
    pass # 서버 환경 등에서는 무시

# 저장
save_path = 'output_with_korean_text.jpg'
image_pil.save(save_path)
print(f"저장 완료! 경로: {save_path}")