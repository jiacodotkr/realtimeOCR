import cv2
import numpy as np
from paddleocr import PPChatOCRv4Doc, PaddleOCR
import time
from collections import deque
import threading

class RealtimeMedicineOCR:
    def __init__(self, api_key=None, use_chatocr=False):
        """
        실시간 약품 정보 탐지 시스템 초기화
        
        Args:
            api_key: 바이두 천범(Qianfan) API 키
            use_chatocr: PP-ChatOCRv4 사용 여부 (False면 일반 OCR만 사용)
        """
        # 기본 OCR 초기화 (한국어 지원)
        # use_angle_cls=True로 설정하면 자동으로 각도 분류 적용됨
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang='korean'
        )
        
        self.use_chatocr = use_chatocr
        
        # PP-ChatOCRv4 설정 (선택적)
        if use_chatocr and api_key:
            self.chat_bot_config = {
                "module_name": "chat_bot",
                "model_name": "ernie-3.5-8k",
                "base_url": "https://qianfan.baidubce.com/v2",
                "api_type": "openai",
                "api_key": api_key,
            }
            
            self.retriever_config = {
                "module_name": "retriever",
                "model_name": "embedding-v1",
                "base_url": "https://qianfan.baidubce.com/v2",
                "api_type": "qianfan",
                "api_key": api_key,
            }
            
            self.pipeline = PPChatOCRv4Doc(
                use_doc_orientation_classify=False,
                use_doc_unwarping=False
            )
        
        # 프레임 처리 상태
        self.current_frame = None
        self.processing = False
        self.last_result = None
        self.fps_queue = deque(maxlen=30)
        
        # 약품 정보 추출할 키 목록
        self.medicine_keys = [
            "약품명", "제조사", "성분", "용법", "용량", 
            "효능", "주의사항", "유효기간"
        ]
    
    def preprocess_frame(self, frame):
        """
        프레임 전처리 - OCR 정확도 향상
        """
        # 크기 조정 (너무 크면 처리 속도 저하)
        height, width = frame.shape[:2]
        if width > 1280:
            scale = 1280 / width
            frame = cv2.resize(frame, None, fx=scale, fy=scale, 
                             interpolation=cv2.INTER_AREA)
        
        return frame
    
    def extract_text_basic(self, frame):
        """
        기본 OCR로 텍스트 추출
        """
        try:
            # cls 파라미터 제거! use_angle_cls는 초기화 시에만 설정
            result = self.ocr.ocr(frame)
            
            if result and result[0]:
                texts = []
                boxes = []
                scores = []
                
                for line in result[0]:
                    box = line[0]
                    text = line[1][0]
                    score = line[1][1]
                    
                    # 신뢰도가 0.5 이상인 것만 추출
                    if score > 0.5:
                        texts.append(text)
                        boxes.append(box)
                        scores.append(score)
                
                return texts, boxes, scores
            
        except Exception as e:
            print(f"OCR 오류: {e}")
        
        return [], [], []
    
    def extract_medicine_info(self, frame_path):
        """
        PP-ChatOCRv4로 약품 정보 추출 (상세 정보 필요시)
        """
        if not self.use_chatocr:
            return None
        
        try:
            # visual prediction
            visual_predict_res = self.pipeline.visual_predict(
                input=frame_path,
                use_common_ocr=True,
                use_seal_recognition=False,
                use_table_recognition=True,
            )
            
            visual_info_list = []
            for res in visual_predict_res:
                visual_info_list.append(res["visual_info"])
            
            # vector 구축
            vector_info = self.pipeline.build_vector(
                visual_info_list, 
                flag_save_bytes_vector=True, 
                retriever_config=self.retriever_config
            )
            
            # 약품 정보 추출
            chat_result = self.pipeline.chat(
                key_list=self.medicine_keys,
                visual_info=visual_info_list,
                vector_info=vector_info,
                mllm_predict_info=None,
                chat_bot_config=self.chat_bot_config,
                retriever_config=self.retriever_config,
            )
            
            return chat_result
            
        except Exception as e:
            print(f"ChatOCR 오류: {e}")
            return None
    
    def draw_results(self, frame, texts, boxes, scores):
        """
        인식 결과를 프레임에 표시
        """
        result_frame = frame.copy()
        
        for text, box, score in zip(texts, boxes, scores):
            # 박스 그리기
            box = np.array(box).astype(np.int32)
            cv2.polylines(result_frame, [box], True, (0, 255, 0), 2)
            
            # 텍스트 표시 (한글 깨짐 방지 위해 영문+숫자만)
            pos = (int(box[0][0]), int(box[0][1]) - 10)
            display_text = f"({score:.2f})"
            cv2.putText(result_frame, display_text, pos,
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        return result_frame
    
    def process_frame_async(self, frame, frame_id):
        """
        비동기로 프레임 처리 (처리 중에도 화면 표시 가능)
        """
        if self.processing:
            return
        
        self.processing = True
        
        try:
            # 기본 OCR 실행
            texts, boxes, scores = self.extract_text_basic(frame)
            self.last_result = (texts, boxes, scores)
            
            # 텍스트 출력 (콘솔에 한글 표시)
            if texts:
                print(f"\n[Frame {frame_id}] 인식된 텍스트:")
                for text, score in zip(texts, scores):
                    print(f"  - {text} (신뢰도: {score:.3f})")
            
            # 약품 관련 키워드 감지시 상세 정보 추출
            medicine_keywords = ['약', '정', '캡슐', '시럽', '연고', 'mg', 'ml', '제약']
            has_medicine = any(any(kw in text for kw in medicine_keywords) 
                             for text in texts)
            
            if has_medicine and self.use_chatocr and frame_id % 30 == 0:
                # 30프레임마다 한 번씩 상세 분석
                temp_path = f"temp_frame_{frame_id}.jpg"
                cv2.imwrite(temp_path, frame)
                medicine_info = self.extract_medicine_info(temp_path)
                if medicine_info:
                    print("\n=== 약품 정보 ===")
                    print(medicine_info)
                    print("================\n")
        
        finally:
            self.processing = False
    
    def run(self, camera_id=0, save_video=False):
        """
        실시간 약품 정보 탐지 시작
        
        Args:
            camera_id: 카메라 장치 번호 (0: 기본 웹캠)
            save_video: 결과 영상 저장 여부
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("카메라를 열 수 없습니다.")
            return
        
        # 카메라 설정
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # 비디오 저장 설정
        if save_video:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('medicine_detection.mp4', fourcc, 20.0, 
                                (1280, 720))
        
        frame_id = 0
        print("실시간 약품 정보 탐지 시작 (종료: 'q' 키)")
        print("'s' 키: 현재 프레임 저장")
        print("'c' 키: 상세 분석 실행")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("프레임을 읽을 수 없습니다.")
                break
            
            start_time = time.time()
            
            # 프레임 전처리
            processed_frame = self.preprocess_frame(frame)
            
            # 비동기 처리
            if not self.processing:
                thread = threading.Thread(
                    target=self.process_frame_async, 
                    args=(processed_frame.copy(), frame_id)
                )
                thread.daemon = True
                thread.start()
            
            # 결과 표시
            if self.last_result:
                texts, boxes, scores = self.last_result
                display_frame = self.draw_results(processed_frame, texts, 
                                                 boxes, scores)
            else:
                display_frame = processed_frame
            
            # FPS 계산
            elapsed = time.time() - start_time
            self.fps_queue.append(1.0 / elapsed if elapsed > 0 else 0)
            avg_fps = np.mean(self.fps_queue)
            
            # 정보 표시
            cv2.putText(display_frame, f"FPS: {avg_fps:.1f}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(display_frame, f"Frame: {frame_id}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            if self.last_result and self.last_result[0]:
                cv2.putText(display_frame, 
                          f"Detected: {len(self.last_result[0])} texts", 
                          (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                          (0, 255, 0), 2)
            
            # 화면 표시
            cv2.imshow('Medicine Detection', display_frame)
            
            # 비디오 저장
            if save_video:
                out.write(display_frame)
            
            # 키 입력 처리
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f'medicine_frame_{frame_id}.jpg'
                cv2.imwrite(filename, display_frame)
                print(f"프레임 저장: {filename}")
            elif key == ord('c'):
                if self.use_chatocr:
                    print("상세 분석 실행 중...")
                    temp_path = f"temp_analysis_{frame_id}.jpg"
                    cv2.imwrite(temp_path, processed_frame)
                    medicine_info = self.extract_medicine_info(temp_path)
                    if medicine_info:
                        print("\n=== 상세 약품 정보 ===")
                        print(medicine_info)
                        print("=====================\n")
            
            frame_id += 1
        
        # 리소스 해제
        cap.release()
        if save_video:
            out.release()
        cv2.destroyAllWindows()
        print("종료되었습니다.")


# 사용 예시
if __name__ == "__main__":
    # 옵션 1: 기본 OCR만 사용 (빠른 속도, API 키 불필요)
    detector = RealtimeMedicineOCR(use_chatocr=False)
    detector.run(camera_id=0, save_video=False)
    
    # 옵션 2: PP-ChatOCRv4 사용 (상세 정보 추출, API 키 필요)
