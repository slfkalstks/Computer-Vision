# -*- coding: utf-8 -*-
"""
실시간 실물 색상 팔레트 추출기 (Real-time Color Picker)
- 웹캠 ROI(타겟팅 박스) 안의 핵심 색상 K가지를 K-Means로 실시간 추출
- 하단에 컬러 팔레트 바 + HEX 코드 + 비중(%) 오버레이
- ROI를 마우스 드래그 / 키보드 / 터미널 입력 / 실행 인자로 자유롭게 지정
- 화면에 현재 ROI 위치값(x, y, w, h) 실시간 표시

조작법
  [마우스 드래그] 새 ROI 박스 그리기
  [W/A/S/D]       ROI 이동(상/좌/하/우)
  [+ / -]         ROI 크기 확대 / 축소
  [R]             ROI를 화면 중앙 기본값으로 리셋
  [C]             터미널에 'x y w h'를 직접 입력해 ROI 지정
  [2~9]           추출 색상 개수 K 변경
  [Space]         정지 / 캡처(화면 + 순수 팔레트 + HEX 텍스트 저장)
  [Q / ESC]       종료
"""

import cv2
import numpy as np
import argparse
from datetime import datetime

# ----------------------------- 설정 값 -----------------------------
DEFAULT_K = 5            # 추출할 색상 개수(기본)
DEFAULT_ROI_SIZE = 250   # 중앙 기본 ROI 한 변 길이(px)
KMEANS_INPUT = 100       # K-Means 연산 전 ROI 축소 크기(100x100) -> 연산량 감소
UPDATE_EVERY = 4         # 몇 프레임마다 K-Means를 갱신할지 (색상 안정화)
PALETTE_H = 90           # 하단 팔레트 바 높이(px)
MIN_ROI = 20             # ROI 최소 크기(px)
MOVE_STEP = 15           # 키보드 이동 한 칸(px)
SIZE_STEP = 20           # 키보드 크기조절 한 칸(px)

# K-Means 종료 조건: 최대 10회 반복 또는 정확도 1.0
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)

# 마우스 드래그 상태(콜백과 메인 루프가 공유)
mouse = {"dragging": False, "x0": 0, "y0": 0, "x1": 0, "y1": 0, "new_roi": None}


# ----------------------------- 유틸 함수 -----------------------------
def rgb_to_hex(rgb):
    """RGB(0~255) 튜플/배열 -> '#RRGGBB' 문자열로 변환."""
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    return "#{:02X}{:02X}{:02X}".format(r, g, b)


def best_text_color(rgb):
    """배경색의 밝기(luminance)에 따라 가독성 좋은 글자색(검/흰) 반환."""
    r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return (0, 0, 0) if luminance > 140 else (255, 255, 255)


def clamp_roi(x, y, w, h, frame_w, frame_h):
    """ROI를 화면(팔레트 바 위쪽 영역) 안으로 보정."""
    max_h = frame_h - PALETTE_H            # 팔레트 바를 침범하지 않도록
    w = max(MIN_ROI, min(w, frame_w))
    h = max(MIN_ROI, min(h, max_h))
    x = max(0, min(x, frame_w - w))
    y = max(0, min(y, max_h - h))
    return int(x), int(y), int(w), int(h)


def extract_palette(roi_bgr, k):
    """
    ROI(BGR) 이미지에서 K-Means로 대표 색상 k개를 추출.
    반환: (colors_rgb, ratios)
      - colors_rgb : (k, 3) RGB 정수 배열, 비중(많은 순)으로 정렬됨
      - ratios     : 각 색상이 차지하는 비율(0~1)
    """
    # 1) 연산량 줄이기: 작은 크기로 축소
    small = cv2.resize(roi_bgr, (KMEANS_INPUT, KMEANS_INPUT),
                       interpolation=cv2.INTER_AREA)

    # 2) BGR -> RGB 색상 공간 변환
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    # 3) 픽셀을 1차원 배열(N x 3)로 펼치고 float32로 변환
    data = np.float32(rgb.reshape((-1, 3)))

    # 4) K-Means 클러스터링 (attempts=3: 초기값 3번 시도 후 best)
    _, labels, centers = cv2.kmeans(
        data, k, None, CRITERIA, 3, cv2.KMEANS_PP_CENTERS
    )
    centers = np.uint8(centers)
    labels = labels.flatten()

    # 5) 군집별 픽셀 수를 세어 비중 큰 순으로 정렬
    counts = np.bincount(labels, minlength=k)
    order = np.argsort(-counts)
    colors_rgb = centers[order]
    ratios = counts[order] / counts.sum()
    return colors_rgb, ratios


def draw_palette_bar(frame, colors_rgb, ratios):
    """프레임 하단에 K등분 팔레트 바 + HEX + 비중(%)을 합성."""
    h, w = frame.shape[:2]
    bar_top = h - PALETTE_H
    k = len(colors_rgb)
    seg_w = w // k

    for i in range(k):
        x0 = i * seg_w
        x1 = (i + 1) * seg_w if i < k - 1 else w   # 마지막 칸은 끝까지 채움

        rgb = colors_rgb[i]
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))   # OpenCV는 BGR
        cv2.rectangle(frame, (x0, bar_top), (x1, h), bgr, thickness=-1)

        txt_color = best_text_color(rgb)
        hex_str = rgb_to_hex(rgb)
        pct_str = "{:.0f}%".format(ratios[i] * 100)

        # HEX (가운데 윗줄)
        (tw, th), _ = cv2.getTextSize(hex_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(frame, hex_str, (x0 + (seg_w - tw) // 2, bar_top + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, txt_color, 2, cv2.LINE_AA)
        # 비중 % (아랫줄)
        (pw, _), _ = cv2.getTextSize(pct_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(frame, pct_str, (x0 + (seg_w - pw) // 2, bar_top + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1, cv2.LINE_AA)

    cv2.line(frame, (0, bar_top), (w, bar_top), (50, 50, 50), 2)
    return frame


def render_palette_image(colors_rgb, ratios, width=600, height=200):
    """캡처용 '순수 팔레트' 이미지(웹캠 화면 없이 색상 칩만) 생성."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    k = len(colors_rgb)
    seg_w = width // k
    for i in range(k):
        x0 = i * seg_w
        x1 = (i + 1) * seg_w if i < k - 1 else width
        rgb = colors_rgb[i]
        img[:, x0:x1] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))   # BGR

        txt_color = best_text_color(rgb)
        hex_str = rgb_to_hex(rgb)
        pct_str = "{:.0f}%".format(ratios[i] * 100)
        (tw, _), _ = cv2.getTextSize(hex_str, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.putText(img, hex_str, (x0 + (seg_w - tw) // 2, height // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, txt_color, 2, cv2.LINE_AA)
        (pw, _), _ = cv2.getTextSize(pct_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.putText(img, pct_str, (x0 + (seg_w - pw) // 2, height // 2 + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, txt_color, 1, cv2.LINE_AA)
    return img


def save_capture(screen_view, colors_rgb, ratios):
    """화면 + 순수 팔레트 이미지 + HEX 텍스트 파일을 한 번에 저장."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    cv2.imwrite(f"capture_{ts}.png", screen_view)

    if colors_rgb is not None:
        cv2.imwrite(f"palette_{ts}.png",
                    render_palette_image(colors_rgb, ratios))
        with open(f"palette_{ts}.txt", "w", encoding="utf-8") as f:
            for c, r in zip(colors_rgb, ratios):
                f.write(f"{rgb_to_hex(c)}  RGB{tuple(int(v) for v in c)}  "
                        f"{r * 100:.1f}%\n")
    print(f"[저장됨] capture_{ts}.png / palette_{ts}.png / palette_{ts}.txt")


def on_mouse(event, x, y, flags, param):
    """마우스 드래그로 새 ROI를 그린다."""
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse["dragging"] = True
        mouse["x0"], mouse["y0"] = x, y
        mouse["x1"], mouse["y1"] = x, y
    elif event == cv2.EVENT_MOUSEMOVE and mouse["dragging"]:
        mouse["x1"], mouse["y1"] = x, y
    elif event == cv2.EVENT_LBUTTONUP and mouse["dragging"]:
        mouse["dragging"] = False
        mouse["x1"], mouse["y1"] = x, y
        rx, ry = min(mouse["x0"], x), min(mouse["y0"], y)
        rw, rh = abs(x - mouse["x0"]), abs(y - mouse["y0"])
        if rw >= MIN_ROI and rh >= MIN_ROI:
            mouse["new_roi"] = (rx, ry, rw, rh)   # 메인 루프가 가져가 적용


def ask_roi_from_terminal():
    """터미널에서 'x y w h'를 입력받아 ROI 튜플 반환(취소 시 None)."""
    try:
        raw = input("새 ROI 좌표 입력 (x y w h): ").split()
        x, y, w, h = (int(v) for v in raw)
        return (x, y, w, h)
    except (ValueError, KeyboardInterrupt):
        print("  입력 취소/형식 오류 → 변경 안 함")
        return None


# ----------------------------- 메인 루프 -----------------------------
def main():
    parser = argparse.ArgumentParser(description="실시간 색상 팔레트 추출기")
    parser.add_argument("--camera", type=int, default=0, help="카메라 인덱스")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        default=None, help="초기 ROI 좌표 (예: --roi 200 150 300 300)")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="추출 색상 개수")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("웹캠을 열 수 없습니다. 카메라 연결을 확인하세요.")
        return

    win = "Real-time Color Picker"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    print("=" * 56)
    print(" 실시간 색상 팔레트 추출기")
    print("  [드래그] ROI 그리기   [WASD] 이동   [+/-] 크기")
    print("  [R] 리셋  [C] 좌표입력  [2~9] 색상수  [Space] 캡처  [Q] 종료")
    print("=" * 56)

    k = max(2, min(args.k, 9))
    roi = None               # (x, y, w, h) — 첫 프레임에서 초기화
    init_roi = tuple(args.roi) if args.roi else None
    frame_count = 0
    last_colors, last_ratios = None, None
    paused = False
    tick_prev = cv2.getTickCount()
    fps = 0.0

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("프레임을 읽지 못했습니다.")
                break
            frame = cv2.flip(frame, 1)               # 거울 모드
            fh, fw = frame.shape[:2]

            # ROI 최초 초기화: 실행 인자 우선, 없으면 화면 중앙 기본값
            if roi is None:
                if init_roi:
                    roi = clamp_roi(*init_roi, fw, fh)
                else:
                    s = DEFAULT_ROI_SIZE
                    roi = clamp_roi((fw - s) // 2, (fh - PALETTE_H - s) // 2,
                                    s, s, fw, fh)

            # 마우스로 새 ROI가 확정되면 적용
            if mouse["new_roi"] is not None:
                roi = clamp_roi(*mouse["new_roi"], fw, fh)
                mouse["new_roi"] = None

            x, y, w, h = roi
            roi_img = frame[y:y + h, x:x + w]

            # 색상 안정화: UPDATE_EVERY 프레임마다 한 번만 K-Means 갱신
            if roi_img.size > 0 and frame_count % UPDATE_EVERY == 0:
                last_colors, last_ratios = extract_palette(roi_img, k)
            frame_count += 1

            # FPS 측정
            tick_now = cv2.getTickCount()
            dt = (tick_now - tick_prev) / cv2.getTickFrequency()
            tick_prev = tick_now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)   # 지수 평활

            display = frame.copy()

            # 타겟팅 박스 + 안내
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, "Put object here", (x, max(20, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

            # 드래그 중이면 미리보기 박스(노란색)
            if mouse["dragging"]:
                cv2.rectangle(display, (mouse["x0"], mouse["y0"]),
                              (mouse["x1"], mouse["y1"]), (0, 255, 255), 1)

            # 현재 ROI 위치값 + FPS + K 표시(좌상단 HUD)
            hud = f"ROI  x:{x}  y:{y}  w:{w}  h:{h}    K:{k}    FPS:{fps:.0f}"
            cv2.putText(display, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 0), 3, cv2.LINE_AA)        # 검정 외곽
            cv2.putText(display, hud, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)  # 흰 글씨

            if last_colors is not None:
                display = draw_palette_bar(display, last_colors, last_ratios)

            current_view = display

        view = current_view.copy()
        if paused:
            cv2.putText(view, "PAUSED / CAPTURED", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)

        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q') or key == 27:             # 종료
            break
        elif key == 32:                              # Space: 정지/캡처
            paused = not paused
            if paused:
                save_capture(current_view, last_colors, last_ratios)
        elif roi is not None and key in (ord('w'), ord('a'), ord('s'), ord('d')):
            x, y, w, h = roi
            if key == ord('w'):
                y -= MOVE_STEP
            elif key == ord('s'):
                y += MOVE_STEP
            elif key == ord('a'):
                x -= MOVE_STEP
            elif key == ord('d'):
                x += MOVE_STEP
            roi = clamp_roi(x, y, w, h, fw, fh)
        elif roi is not None and key in (ord('+'), ord('='), ord('-'), ord('_')):
            x, y, w, h = roi
            d = SIZE_STEP if key in (ord('+'), ord('=')) else -SIZE_STEP
            # 중심을 유지한 채 크기 조절
            roi = clamp_roi(x - d // 2, y - d // 2, w + d, h + d, fw, fh)
        elif key == ord('r'):                        # 리셋
            s = DEFAULT_ROI_SIZE
            roi = clamp_roi((fw - s) // 2, (fh - PALETTE_H - s) // 2, s, s, fw, fh)
        elif key == ord('c'):                        # 터미널 좌표 입력
            entered = ask_roi_from_terminal()
            if entered:
                roi = clamp_roi(*entered, fw, fh)
        elif ord('2') <= key <= ord('9'):            # K 변경
            k = key - ord('0')
            frame_count = 0                          # 즉시 재계산 유도

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
