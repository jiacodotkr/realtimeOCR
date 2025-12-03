import cv2
import numpy as np
from paddleocr import PaddleOCR
import time
from collections import deque
import threading
import traceback

class RealtimeMedicineOCR:
    def __init__(self):
        """
        실시간 약품 정보 탐지 시스템 초기화
        """
        print("PaddleOCR 초기화 중...")
        try:
            # 기본 OCR 초기화 (한국어 지원)
            self.ocr = PaddleOCR(
                use_angle_cls=True,
                lang='korean'
            )
            print("PaddleOCR 초기화 완료!")
        except Exception as e:
            print(f"OCR 초기화 오류: {e}")
            raise
        
        # 프레임 처리 상태
        self.processing = False
        self.last_result = None
        self.fps_queue = deque(maxlen=30)
        self.error_count = 0
        self.success_count = 0
    
    def is_valid_frame(self, frame):
        """
        프레임 유효성 검사
        """
        if frame is None:
            return False
        if frame.size == 0:
            return False
        if len(frame.shape) != 3:
            return False
        if frame.shape[0] < 10 or frame.shape[1] < 10:
            return False
        return True
    
    def preprocess_frame(self, frame):
        """
        프레임 전처리 - OCR 정확도 향상
        """
        try:
            # 크기 조정
            height, width = frame.shape[:2]
            if width > 1280:
                scale = 1280 / width
                frame = cv2.resize(frame, None, fx=scale, fy=scale, 
                                 interpolation=cv2.INTER_AREA)
            
            # 프레임이 너무 어두우면 밝기 조정
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            
            if mean_brightness < 80:
                # 너무 어두움 - 밝기 증가
                frame = cv2.convertScaleAbs(frame, alpha=1.3, beta=30)
            
            return frame
        except Exception as e:
            print(f"전처리 오류: {e}")
            return frame
    
    def extract_text_safe(self, frame):
        """
        안전한 OCR 텍스트 추출
        """
        texts = []
        boxes = []
        scores = []
        
        try:
            # 프레임 유효성 검사
            if not self.is_valid_frame(frame):
                return texts, boxes, scores
            
            # OCR 실행 (deprecated 경고 무시)
            result = self.ocr.ocr(frame)
            
            # 결과 검증
            if result is None:
                return texts, boxes, scores
            
            if not isinstance(result, list) or len(result) == 0:
                return texts, boxes, scores
            
            if result[0] is None:
                return texts, boxes, scores
            
            # 결과 파싱
            for line in result[0]:
                try:
                    if line is None or len(line) < 2:
                        continue
                    
                    box = line[0]
                    if line[1] is None or len(line[1]) < 2:
                        continue
                    
                    text = line[1][0]
                    score = line[1][1]
                    
                    # 유효성 검사
                    if text is None or text == "":
                        continue
                    
                    if score is None or score < 0.5:
                        continue
                    
                    texts.append(str(text))
                    boxes.append(box)
                    scores.append(float(score))
                    
                except (IndexError, TypeError, ValueError) as e:
                    # 개별 라인 파싱 오류는 무시하고 계속
                    continue
            
            self.success_count += 1
            
        except Exception as e:
            self.error_count += 1
            # 오류가 너무 많으면 출력
            if self.error_count % 10 == 0:
                print(f"OCR 오류 (총 {self.error_count}회): {type(e).__name__}")
        
        return texts, boxes, scores
    
    def draw_results(self, frame, texts, boxes, scores):
        """
        인식 결과를 프레임에 표시
        """
        try:
            result_frame = frame.copy()
            
            for i, (text, box, score) in enumerate(zip(texts, boxes, scores)):
                try:
                    # 박스 그리기
                    box = np.array(box).astype(np.int32)
                    cv2.polylines(result_frame, [box], True, (0, 255, 0), 2)
                    
                    # 신뢰도만 표시 (한글 깨짐 방지)
                    pos = (int(box[0][0]), int(box[0][1]) - 10)
                    cv2.putText(result_frame, f"{score:.2f}", pos,
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                except Exception as e:
                    continue
            
            return result_frame
        except Exception as e:
            return frame
    
    def process_frame_async(self, frame, frame_id):
        """
        비동기로 프레임 처리
        """
        if self.processing:
            return
        
        self.processing = True
        
        try:
            # 기본 OCR 실행
            texts, boxes, scores = self.extract_text_safe(frame)
            self.last_result = (texts, boxes, scores)
            
            # 텍스트 출력 (콘솔에 한글 표시)
            if texts and len(texts) > 0:
                print(f"\n[Frame {frame_id}] 인식 성공: {len(texts)}개")
                for text, score in zip(texts, scores):
                    print(f"  - {text} ({score:.3f})")
        
        except Exception as e:
            print(f"처리 오류: {type(e).__name__}")
        
        finally:
            self.processing = False
    
    def run(self, camera_id=0, process_interval=15):
        """
        실시간 약품 정보 탐지 시작
        
        Args:
            camera_id: 카메라 장치 번호 (0: 기본 웹캠)
            process_interval: OCR 실행 간격 (프레임 수)
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            print("카메라를 열 수 없습니다.")
            return
        
        # 카메라 설정
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_id = 0
        last_process_frame = -process_interval
        
        print("\n======================")
        print("실시간 약품 정보 탐지 시작")
        print("======================")
        print("'q' 키: 종료")
        print("'s' 키: 현재 프레임 저장")
        print("'p' 키: OCR 즉시 실행")
        print(f"자동 OCR 간격: {process_interval} 프레임\n")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("프레임을 읽을 수 없습니다.")
                    time.sleep(0.1)
                    continue
                
                start_time = time.time()
                
                # 프레임 전처리
                processed_frame = self.preprocess_frame(frame)
                
                # 일정 간격으로 OCR 실행
                should_process = (frame_id - last_process_frame) >= process_interval
                
                if should_process and not self.processing:
                    last_process_frame = frame_id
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
                
                if self.processing:
                    cv2.putText(display_frame, "Processing...", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                
                if self.last_result and self.last_result[0]:
                    cv2.putText(display_frame, 
                              f"Detected: {len(self.last_result[0])} texts", 
                              (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, 
                              (0, 255, 0), 2)
                
                # 통계 표시
                total = self.success_count + self.error_count
                if total > 0:
                    success_rate = (self.success_count / total) * 100
                    cv2.putText(display_frame, 
                              f"Success: {success_rate:.1f}%", 
                              (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 
                              (255, 255, 0), 2)
                
                # 화면 표시
                cv2.imshow('Medicine Detection', display_frame)
                
                # 키 입력 처리
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n종료 요청...")
                    break
                elif key == ord('s'):
                    filename = f'medicine_frame_{frame_id}.jpg'
                    cv2.imwrite(filename, display_frame)
                    print(f"프레임 저장: {filename}")
                elif key == ord('p'):
                    if not self.processing:
                        print("즉시 OCR 실행...")
                        last_process_frame = frame_id
                        thread = threading.Thread(
                            target=self.process_frame_async, 
                            args=(processed_frame.copy(), frame_id)
                        )
                        thread.daemon = True
                        thread.start()
                
                frame_id += 1
        
        except KeyboardInterrupt:
            print("\n\nCtrl+C 감지, 종료 중...")
        
        except Exception as e:
            print(f"\n예상치 못한 오류: {e}")
            traceback.print_exc()
        
        finally:
            # 리소스 해제
            print("\n리소스 정리 중...")
            cap.release()
            cv2.destroyAllWindows()
            
            # 통계 출력
            print("\n======================")
            print("실행 통계")
            print("======================")
            print(f"총 처리 시도: {self.success_count + self.error_count}")
            print(f"성공: {self.success_count}")
            print(f"실패: {self.error_count}")
            if self.success_count + self.error_count > 0:
                success_rate = (self.success_count / (self.success_count + self.error_count)) * 100
                print(f"성공률: {success_rate:.1f}%")
            print("종료되었습니다.")


# 사용 예시
if __name__ == "__main__":
    # 기본 OCR 사용 (안정적, 빠른 속도)
    detector = RealtimeMedicineOCR()
    detector.run(camera_id=0, process_interval=15)  # 15프레임마다 OCR 실행
