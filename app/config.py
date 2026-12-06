"""Конфигурация через переменные окружения / .env (префикс ANPR_)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.model import DEFAULT_CHARSET

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ANPR_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # ---------------------------------------------------------------- распознавание
    recognizer_weights: Path = ROOT / "best_accuracy.pth"
    charset: str = DEFAULT_CHARSET
    preprocess: str = Field("resize", description="resize | pad")
    contrast_boost: bool = False
    quantize: bool = Field(False, description="dynamic int8 для LSTM/Linear (быстрее на CPU)")
    text_head: str = "anpr"
    type_head: str = "ctype"
    #: Двухстрочные квадратные пластины (прицепы). Включено: чекпоинт v2+ читает их
    #: развёрткой (unfold) за один проход — прицепы 3/4 у v2 и 4/4 у v3 на эталоне,
    #: 81% на отложенной выборке. С чекпоинтом v1 (0/4) ставить False: режим split
    #: уходил там на двойное чтение — 36% кропов на видео, 184 мс против 97.
    #: Задержку unfold на видео отдельно не замеряли.
    two_line: bool = True
    two_line_mode: str = Field(
        "unfold",
        description="split — строки читаются по отдельности (чекпоинт как есть); "
        "unfold — кроп разворачивается в одну строку и читается за проход. "
        "unfold требует чекпоинта, дообученного tools.train_recog.",
    )
    type_head_colors: str = Field(
        "yellow,green",
        description="цвета фона, для которых вывод второй головы идёт в кандидаты: "
        "её алфавит (цифры + H + M) совпадает с алфавитом цветных номеров УЗ. "
        "Кандидат побеждает только при совпадении с форматом, вреда нет. "
        "Проверено на 39 цветных: +1 из 39, на жёлтых 0 — гипотеза не подтвердилась.",
    )

    # ---------------------------------------------------------------- модель машины
    #: Веса классификатора моделей машин (tools.train_vehicles). Пусто — выключено:
    #: детекция машин и классификатор стоят +70 мс медианы на фото (замер на CPU).
    #: Пока только для фото (REST); в видеопоток не встроено.
    vehicle_weights: Path | None = None
    vehicle_min_conf: float = Field(0.5, description="ниже — модель машины не называется")

    # ---------------------------------------------------------------- детектор
    detector_weights: Path = ROOT / "models" / "anpr-det-v1.pt"
    det_imgsz: int = 640
    det_conf: float = 0.35
    det_iou: float = 0.5
    det_max_det: int = 20
    #: второй проход в большем разрешении, если в первом ничего не нашлось.
    #: Дёшево (платим только за пустые кадры), но вытаскивает мелкие и косые пластины.
    det_retry_imgsz: int = Field(1536, description="0 = выключить второй проход")
    det_retry_conf: float = 0.10
    #: Второй проход стоит ~366 мс и оправдан для одиночного фото. На видео кадр без
    #: пластины — норма, а следующий шанс придёт через 150 мс, поэтому для потоков
    #: и WebSocket он по умолчанию выключен.
    det_retry_in_stream: bool = False

    # ---------------------------------------------------------------- пайплайн
    device: str = "cpu"
    torch_threads: int = 4
    workers: int = Field(2, description="потоков инференса (event loop не блокируется)")
    crop_padding: float = 0.06
    min_plate_width: int = 24
    rec_min_conf: float = 0.30
    format_constraint: bool = Field(True, description="выбор варианта по формату номера УЗ")
    beam_topk: int = 3
    beam_width: int = 12

    # ------------------------------------------------------------- видеопоток
    # У фото и видео разные оптимумы, и код это уже признаёт (см. det_retry_in_stream).
    # На фото есть один кадр и один шанс — берём максимум полноты. На видео кадров
    # десятки, зато важна частота, поэтому детектор мельче, мелкие пластины
    # отбрасываются, а прочитанный номер не перечитывается без повода.
    #
    # Замер на видео 1280x720, 1163 кадра, 9 проверяемых номеров:
    #   как было (640, порог 24, чтение каждый кадр)   6.7 FPS   9/9   8 ложных
    #   как стало (480, порог 70, чтение по нужде)    30.7 FPS   9/9   1 ложное
    stream_det_imgsz: int = Field(480, description="imgsz детектора в потоке; 0 = как det_imgsz")
    #: Кроп уже 70 px модель читает уверенно и неправильно: на замере пластина
    #: 58x28 давала мусор с conf 0.965, причём её не смог прочитать и человек.
    #: Лучше промолчать, чем выдать правдоподобный неверный номер.
    stream_min_plate_width: int = Field(70, description="0 = как min_plate_width")
    #: Главный выключатель экономии. False возвращает старое поведение —
    #: распознавание каждой пластины в каждом кадре.
    skip_confirmed: bool = True
    #: Перечитать подтверждённый номер, если пластина выросла во столько раз:
    #: машина подъехала, кадр лучше прежнего. Без этого теряются номера,
    #: закрепившиеся по дальним кадрам (на замере — два из девяти).
    recheck_growth: float = 1.4
    #: ...либо просто раз в столько кадров обработки — страховка от застоя.
    recheck_frames: int = 15

    # ---------------------------------------------------------------- трекинг
    track_iou: float = 0.25
    track_max_age: int = 20
    track_by_text: bool = Field(
        True,
        description="доклеивать трек по совпадению текста, если IoU не сработал "
        "(съёмка на ходу, проезд по парковке)",
    )
    min_votes: int = 3
    event_cooldown_s: float = 8.0
    event_update_margin: float = Field(
        1.25, description="во сколько раз новый лидер должен перевесить уже отданный текст"
    )
    event_update_min_interval: float = 1.0

    # ---------------------------------------------------------------- хранение
    db_path: Path = ROOT / "data" / "anpr.db"
    save_snapshots: bool = True
    snapshot_dir: Path = ROOT / "data" / "snapshots"
    events_keep: int = 200_000

    # ---------------------------------------------------------------- сервер
    api_key: str = ""
    cors_origins: str = "*"
    ws_jpeg_quality: int = 70

    @property
    def stream_imgsz(self) -> int:
        """imgsz детектора для видео: 0 означает «не отличать поток от фото»."""
        return self.stream_det_imgsz or self.det_imgsz

    @property
    def stream_min_width(self) -> int:
        return self.stream_min_plate_width or self.min_plate_width

    @property
    def type_head_color_set(self) -> set[str]:
        return {c.strip() for c in self.type_head_colors.split(",") if c.strip()}

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
