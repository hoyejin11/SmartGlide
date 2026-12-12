# serial_reader.py — 아두이노 시리얼 수신 전담. 스레드+큐로 메인 루프 렉 방지.
# 포트 찾기: python serial_reader.py  (연결된 포트 목록 출력)
import queue
import threading

import serial


class Reader:
    def __init__(self, port, baud=115200):
        self.ser = serial.Serial(port, baud, timeout=1)
        self.q = queue.Queue()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):                                 # 수신 전담 스레드
        while True:
            try:
                line = self.ser.readline().decode(errors="ignore").strip()
            except Exception:
                continue                            # 케이블 순간 접촉불량 등은 건너뜀
            parts = line.split(",")
            if len(parts) == 15:                    # 필드 수 검증 — 깨진 줄 폐기
                try:
                    self.q.put([float(x) for x in parts])
                except ValueError:
                    pass

    def get_new(self):
        """메인 루프 호출: 큐에 쌓인 원시 행 전부 회수"""
        rows = []
        while not self.q.empty():
            rows.append(self.q.get())
        return rows

    def send(self, msg):
        """서보 명령: 'S:65' 또는 'E:90' (개행은 여기서 추가)"""
        self.ser.write((msg + "\n").encode())


def list_ports():
    from serial.tools import list_ports as lp
    return [(p.device, p.description) for p in lp.comports()]


if __name__ == "__main__":
    ports = list_ports()
    if not ports:
        print("연결된 시리얼 포트 없음 — USB 케이블(데이터 지원)과 드라이버(CH340) 확인")
    for dev, desc in ports:
        print(f"{dev}  ({desc})")
