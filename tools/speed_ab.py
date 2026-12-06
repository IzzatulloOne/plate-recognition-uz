"""A/B скорости видеопайплайна: skip_confirmed ВЫКЛ (старый порядок, читает каждый
кадр) vs ВКЛ (новый — трекинг до распознавания, подтверждённые номера не перечитываются).

Один клип гоняется через TrackedSession дважды — одинаковые кадры и настройки,
разница только в skip_confirmed. Меряется только время process() (декодирование
кадра не входит). Печатает throughput и число вызовов распознавателя — именно его
сокращает оптимизация.

Запуск из корня проекта:
  ./.venv/bin/python speed_ab.py --video clip.mp4 [--frames 400] [--stride 1]
"""

import argparse
import time

import cv2

from app.config import settings
from app.core.pipeline import ANPRPipeline, TrackedSession


def run(pipe: ANPRPipeline, skip: bool, frames_cap: int, stride: int, video: str):
    cfg = settings.model_copy(update={"skip_confirmed": skip})
    sess = TrackedSession(pipe, cfg, source="bench")

    # считаем, сколько пластин реально ушло в распознаватель
    orig = pipe.recognize_crops
    calls = [0]

    def wrapped(dets, crops, *a, **k):
        calls[0] += len(dets)
        return orig(dets, crops, *a, **k)

    pipe.recognize_crops = wrapped
    cap = cv2.VideoCapture(video)
    n, t, idx = 0, 0.0, -1
    try:
        while n < frames_cap:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % stride:
                continue
            t0 = time.perf_counter()
            sess.process(frame)
            t += time.perf_counter() - t0
            n += 1
    finally:
        cap.release()
        pipe.recognize_crops = orig
    return n, t, calls[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True, help="путь к клипу (сырое видео с машинами)")
    ap.add_argument("--frames", type=int, default=400, help="сколько кадров обработать")
    ap.add_argument("--stride", type=int, default=1, help="брать каждый N-й кадр")
    args = ap.parse_args()

    pipe = ANPRPipeline(settings)
    print("прогрев (вне замера, чтобы порядок прогонов не искажал числа) ...", flush=True)
    run(pipe, True, 8, args.stride, args.video)  # результат отбрасываем
    print("прогон OLD (skip_confirmed=false, читает каждый кадр) ...", flush=True)
    n0, t0, c0 = run(pipe, False, args.frames, args.stride, args.video)
    print("прогон NEW (skip_confirmed=true) ...", flush=True)
    n1, t1, c1 = run(pipe, True, args.frames, args.stride, args.video)

    fps0 = n0 / t0 if t0 else 0.0
    fps1 = n1 / t1 if t1 else 0.0
    print(f"\nкадров обработано: {n0} (столько же в обоих прогонах)")
    print(f"OLD: {fps0:6.1f} кадр/с   {t0:6.1f} c   вызовов распознавателя {c0}")
    print(f"NEW: {fps1:6.1f} кадр/с   {t1:6.1f} c   вызовов распознавателя {c1}")
    print(f"\nускорение x{fps1 / max(fps0, 1e-9):.2f}   "
          f"распознаваний меньше в {c0 / max(c1, 1):.1f} раз")
    print(
        "\nУСЛОВИЯ (писать рядом с числом): "
        f"клип={args.video}, {n0} кадров, CPU, одни настройки, разница только skip_confirmed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
