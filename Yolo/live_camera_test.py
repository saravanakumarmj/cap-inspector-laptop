import time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

MODEL_PATH = Path("runs/classify/runs/caps_cls/printed_vs_non/weights/best.pt")  # or best.pt

# C:\Users\sarav\Documents\1. Hello Business\AI Product\cap-inspector\runs\classify\runs\caps_cls\printed_vs_non\weights\best.pt
CAM_INDEX = 0
IMGSZ = 128
NON_PRINTED_THRESH = 0.65  # raise if glare causes false stops
FLAG_DIR = Path("flagged")


def main():
    FLAG_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {CAM_INDEX}")

    stop_requested = False
    cap_id = 0
    last_infer_t = 0.0
    min_interval_s = 0.25
    latencies_ms = []

    # Warmup
    dummy = np.zeros((IMGSZ, IMGSZ, 3), dtype=np.uint8)
    model.predict(source=dummy, imgsz=IMGSZ, verbose=False)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.perf_counter()
        status_text = "STOPPED (press 'r' after removing jar)" if stop_requested else "RUNNING"

        if not stop_requested and (now - last_infer_t) >= min_interval_s:
            last_infer_t = now
            cap_id += 1

            t0 = time.perf_counter()
            res = model.predict(source=frame, imgsz=IMGSZ, verbose=False)[0]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            names = res.names
            probs = res.probs.data.cpu().numpy()
            non_printed_idx = next(i for i, n in names.items() if n == "non_printed")
            p_non_printed = float(probs[non_printed_idx])

            if p_non_printed >= NON_PRINTED_THRESH:
                stop_requested = True
                out_path = FLAG_DIR / f"cap_{cap_id:06d}_p{p_non_printed:.2f}.jpg"
                cv2.imwrite(str(out_path), frame)
                print(f"[STOP] cap_id={cap_id} p_non_printed={p_non_printed:.3f} saved={out_path}")

        if latencies_ms:
            p50 = np.percentile(latencies_ms[-200:], 50)
            hud = f"{status_text} | cap={cap_id} | p50={p50:.1f}ms"
        else:
            hud = f"{status_text} | cap={cap_id}"

        cv2.putText(frame, hud, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Cap Inspection", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            stop_requested = False
            print("[RESUME] Operator cleared jar.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()