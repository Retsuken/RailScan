import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import font_manager
import warnings
import os
import cv2
from ultralytics import YOLO
from pathlib import Path
import sys
from datetime import datetime
from PIL import Image
import subprocess


# Настраиваем русские шрифты
def setup_russian_font():
    """Настройка русских шрифтов для matplotlib"""
    try:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    except Exception as e:
        print(f"⚠️ Не удалось настроить русский шрифт: {e}")


setup_russian_font()


@dataclass
class TimeInterval:
    """Класс для представления временного интервала"""
    start_time: float  # в секундах
    end_time: float  # в секундах
    class_id: int
    class_name: str = ""

    def duration(self) -> float:
        return self.end_time - self.start_time

    def to_dict(self) -> dict:
        return {
            "start_time": round(self.start_time, 3),
            "end_time": round(self.end_time, 3),
            "duration": round(self.duration(), 3),
            "class_id": self.class_id,
            "class_name": self.class_name
        }


class DetectionFrameSaver:
    """
    Класс для сохранения кадров с обнаруженными объектами
    """

    def __init__(self, class_names: Dict[int, str]):
        self.class_names = class_names
        self.color_palette = self._get_color_palette()

    def _get_color_palette(self) -> Dict[int, Tuple]:
        """Цветовая палитра для классов (BGR для OpenCV)"""
        return {
            0: (0, 0, 255),  # Красный - side_frame
            1: (255, 0, 0),  # Синий - wheel
            2: (0, 255, 255),  # Желтый - axle_box
            3: (0, 255, 0),  # Зеленый - spring_unit
        }

    def get_color_for_class(self, class_id: int) -> Tuple:
        """Получить цвет для класса"""
        return self.color_palette.get(class_id, (128, 128, 128))

    def save_detection_frames(self,
                              results: List,
                              output_dir: Path,
                              fps: float = 30.0,
                              save_mode: str = "keyframes") -> Dict:
        """
        Сохраняет кадры с обнаруженными объектами
        """
        frames_dir = output_dir / "detection_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        print(f"📸 Сохраняю кадры в: {frames_dir}")

        frames_info = {
            "total_frames": len(results),
            "saved_frames": 0,
            "frames_with_detections": 0,
            "detection_count_by_class": {i: 0 for i in range(4)},
            "frame_files": []
        }

        # Обрабатываем каждый кадр
        for frame_idx, result in enumerate(results):
            frame_time = frame_idx / fps

            # Определяем, нужно ли сохранять этот кадр
            should_save = self._should_save_frame(frame_idx, result, save_mode, fps)

            if should_save:
                # Сохраняем кадр с детекциями
                frame_path = frames_dir / f"frame_{frame_idx:06d}.jpg"
                frame_img = self._create_detection_frame(result, frame_idx, frame_time)

                if frame_img is not None:
                    try:
                        cv2.imwrite(str(frame_path), frame_img)
                        frames_info["saved_frames"] += 1
                        frames_info["frame_files"].append({
                            "path": str(frame_path.relative_to(output_dir)),
                            "frame_idx": frame_idx,
                            "time": frame_time,
                            "detections": len(result.boxes) if result.boxes else 0
                        })

                        if result.boxes and len(result.boxes) > 0:
                            frames_info["frames_with_detections"] += 1

                            # Считаем детекции по классам
                            for cls in result.boxes.cls.cpu().numpy().astype(int):
                                if 0 <= cls < 4:
                                    frames_info["detection_count_by_class"][cls] += 1
                    except Exception as e:
                        print(f"⚠️ Ошибка сохранения кадра {frame_idx}: {e}")

        print(f"✅ Сохранено кадров: {frames_info['saved_frames']}/{len(results)}")
        print(f"🎯 Кадров с детекциями: {frames_info['frames_with_detections']}")

        return frames_info

    def _should_save_frame(self,
                           frame_idx: int,
                           result,
                           save_mode: str,
                           fps: float) -> bool:
        """Определяет, нужно ли сохранять кадр"""
        has_detections = result.boxes is not None and len(result.boxes) > 0

        if save_mode == "all":
            return True
        elif save_mode == "detected_only":
            return has_detections
        else:  # keyframes
            save_interval = max(1, int(fps * 0.5))  # 2 кадра в секунду
            return (frame_idx % save_interval == 0) or has_detections

    def _create_detection_frame(self, result, frame_idx: int, frame_time: float) -> Optional[np.ndarray]:
        """
        Создает кадр с обнаруженными объектами и масками
        """
        if result.orig_img is None:
            return None

        try:
            # Получаем оригинальное изображение
            frame = result.orig_img.copy()

            # Конвертируем в BGR если нужно
            if len(frame.shape) == 3:
                if frame.shape[2] == 3:  # RGB
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                elif frame.shape[2] == 4:  # RGBA
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

            # Создаем слой для масок
            mask_layer = np.zeros_like(frame, dtype=np.uint8)

            # Сначала обрабатываем маски, если они есть
            if result.masks is not None and len(result.masks) > 0:
                masks = result.masks.data.cpu().numpy()

                for i, mask in enumerate(masks):
                    if i < len(result.boxes.cls):
                        cls_id = int(result.boxes.cls[i])
                        color = self.get_color_for_class(cls_id)

                        try:
                            # Получаем бинарную маску
                            binary_mask = (mask > 0.5).astype(np.uint8) * 255

                            # Масштабируем маску до размера изображения
                            mask_resized = cv2.resize(binary_mask,
                                                      (frame.shape[1], frame.shape[0]))

                            # Создаем цветную маску
                            colored_mask = np.zeros_like(frame, dtype=np.uint8)
                            colored_mask[:] = color

                            # Применяем маску
                            colored_mask = cv2.bitwise_and(colored_mask, colored_mask,
                                                           mask=mask_resized)

                            # Добавляем к слою
                            mask_layer = cv2.add(mask_layer, colored_mask)
                        except Exception as e:
                            print(f"⚠️ Ошибка обработки маски {i}: {e}")
                            continue

            # Затем обрабатываем bounding boxes
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, cls_id, conf in zip(boxes, class_ids, confidences):
                    if cls_id in self.class_names:
                        color = self.get_color_for_class(cls_id)
                        x1, y1, x2, y2 = map(int, box)

                        # Рисуем bounding box
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                        # Добавляем подпись
                        label = f"{self.class_names[cls_id]}:{conf:.2f}"
                        (text_width, text_height), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
                        )

                        # Фон для текста
                        cv2.rectangle(frame, (x1, y1 - text_height - 5),
                                      (x1 + text_width, y1), color, -1)

                        # Текст
                        cv2.putText(frame, label, (x1, y1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            # Объединяем маски с изображением (с прозрачностью)
            frame = cv2.addWeighted(frame, 1.0, mask_layer, 0.3, 0)

            # Добавляем информационную панель
            frame = self._add_info_panel(frame, frame_idx, frame_time, result)

            return frame

        except Exception as e:
            print(f"❌ Ошибка создания кадра {frame_idx}: {e}")
            return None

    def _add_info_panel(self, frame: np.ndarray, frame_idx: int,
                        frame_time: float, result) -> np.ndarray:
        """Добавляет информационную панель к кадру"""
        h, w = frame.shape[:2]

        # Создаем панель вверху
        panel_height = 60
        panel = np.zeros((panel_height, w, 3), dtype=np.uint8)
        panel[:] = (40, 40, 40)  # Темно-серый

        # Добавляем текст
        info_texts = [
            f"Кадр: {frame_idx}",
            f"Время: {frame_time:.2f}с",
            f"Объектов: {len(result.boxes) if result.boxes else 0}",
            f"Маски: {len(result.masks) if result.masks else 0}"
        ]

        y_offset = 20
        x_offset = 10

        for text in info_texts:
            cv2.putText(panel, text, (x_offset, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            y_offset += 20
            if y_offset >= panel_height:
                y_offset = 20
                x_offset += 150

        # Объединяем панель с кадром
        combined = np.vstack([panel, frame])

        return combined

    def create_montage(self, frames_dir: Path, output_image: Path,
                       grid_size: Tuple[int, int] = (4, 4)) -> bool:
        """
        Создает монтаж из нескольких кадров
        """
        frame_files = sorted(frames_dir.glob("*.jpg"))

        if not frame_files:
            print(f"❌ Нет кадров для монтажа")
            return False

        # Берем первые N кадров для монтажа
        n_frames = min(len(frame_files), grid_size[0] * grid_size[1])
        selected_frames = frame_files[:n_frames]

        # Читаем кадры
        frames = []
        for frame_file in selected_frames:
            frame = cv2.imread(str(frame_file))
            if frame is not None:
                # Приводим к одинаковому размеру
                frame_resized = cv2.resize(frame, (300, 200))
                frames.append(frame_resized)

        if not frames:
            return False

        # Создаем сетку
        rows, cols = grid_size
        frame_height, frame_width = frames[0].shape[:2]

        montage = np.zeros((rows * frame_height, cols * frame_width, 3), dtype=np.uint8)

        for idx, frame in enumerate(frames):
            if idx >= rows * cols:
                break
            row = idx // cols
            col = idx % cols
            y1 = row * frame_height
            y2 = y1 + frame_height
            x1 = col * frame_width
            x2 = x1 + frame_width
            montage[y1:y2, x1:x2] = frame

        # Добавляем заголовок
        cv2.putText(montage, "Обнаружение частей вагонов", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Сохраняем
        cv2.imwrite(str(output_image), montage)
        print(f"✅ Монтаж сохранен: {output_image}")
        return True


class WagonTimelineAnalyzer:
    """
    Анализатор таймлайна для детекции частей вагонов
    """

    def __init__(self, model_path: str, class_names: Dict[int, str]):
        self.model_path = model_path
        self.class_names = class_names
        self.model = None
        self.frame_saver = DetectionFrameSaver(class_names)
        self._load_model()

    def _load_model(self):
        """Загружает модель YOLO"""
        try:
            print(f"🚀 Загружаю модель: {self.model_path}")
            self.model = YOLO(self.model_path)
            print(f"✅ Модель загружена успешно")
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            raise

    def process_video(self,
                      video_path: str,
                      output_dir: str = "wagon_timeline_reports",
                      save_frames: bool = True,
                      frames_mode: str = "keyframes") -> Tuple[Dict, float, Dict]:
        """
        Обрабатывает видео и создает полный отчет
        """
        if not os.path.exists(video_path):
            print(f"❌ Видео файл не найден: {video_path}")
            return {}, 0, {}

        # Получаем информацию о видео
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_duration = total_frames / fps if fps > 0 else 0
        cap.release()

        print("\n📹 ИНФОРМАЦИЯ О ВИДЕО:")
        print(f"   📁 Файл: {os.path.basename(video_path)}")
        print(f"   ⏱️  Длительность: {video_duration:.2f} сек")
        print(f"   🎞️  Кадров: {total_frames}")
        print(f"   📊 FPS: {fps:.2f}")

        # Создаем директорию для отчетов
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Обрабатываем видео с помощью YOLO
        print("\n🎯 Обрабатываю видео с помощью YOLO...")

        # Собираем все результаты для сохранения кадров
        all_results = []

        try:
            # Обрабатываем видео потоком
            results_generator = self.model.predict(
                source=video_path,
                stream=True,
                save=False,
                verbose=False,
                conf=0.25,
                iou=0.45,
                imgsz=640,
                max_det=100
            )

            # Собираем результаты и анализируем кадры
            frames_data = []

            for frame_idx, result in enumerate(results_generator):
                if frame_idx % 30 == 0:
                    progress = (frame_idx / total_frames) * 100
                    print(f"   📈 Обработано: {frame_idx}/{total_frames} кадров ({progress:.1f}%)")

                all_results.append(result)
                frame_data = self._analyze_frame(result, frame_idx, fps)
                frames_data.append(frame_data)

            print(f"✅ Обработано {len(frames_data)} кадров")

        except Exception as e:
            print(f"❌ Ошибка при обработке видео: {e}")
            return {}, 0, {}

        # Сохраняем кадры с обнаружениями
        frames_info = {}
        if save_frames and all_results:
            print("\n📸 Сохраняю кадры с обнаружениями...")
            try:
                frames_info = self.frame_saver.save_detection_frames(
                    all_results, output_path, fps, frames_mode
                )

                # Создаем монтаж
                montage_path = output_path / "detection_montage.jpg"
                self.frame_saver.create_montage(
                    output_path / "detection_frames", montage_path
                )

            except Exception as e:
                print(f"⚠️ Ошибка сохранения кадров: {e}")
                frames_info = {
                    "saved_frames": 0,
                    "frames_with_detections": 0,
                    "detection_count_by_class": {}
                }

        # Создаем таймлайн интервалов
        intervals = self._create_timeline_intervals(frames_data, fps)

        # Генерируем отчеты
        self._generate_reports(intervals, video_duration, output_path, frames_info)

        # Визуализируем таймлайн
        self._create_timeline_chart(intervals, video_duration, output_path)

        # Создаем HTML отчет с кадрами
        self._create_html_report(output_path, intervals, video_duration, frames_info)

        return intervals, video_duration, frames_info

    def _analyze_frame(self, result, frame_idx: int, fps: float) -> Dict:
        """Анализирует один кадр"""
        frame_time = frame_idx / fps

        frame_data = {
            "frame_idx": frame_idx,
            "time": frame_time,
            "objects": []
        }

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, cls_id, conf in zip(boxes, class_ids, confidences):
                if cls_id in self.class_names:
                    obj_data = {
                        "class_id": int(cls_id),
                        "class_name": self.class_names[int(cls_id)],
                        "confidence": float(conf),
                        "bbox": box.tolist(),
                        "time": frame_time
                    }
                    frame_data["objects"].append(obj_data)

        return frame_data

    def _create_timeline_intervals(self, frames_data: List[Dict], fps: float) -> Dict[int, List[TimeInterval]]:
        """Создает временные интервалы"""
        intervals = {class_id: [] for class_id in self.class_names.keys()}
        n_frames = len(frames_data)

        for class_id in self.class_names.keys():
            current_start = None
            gap_counter = 0
            max_gap_frames = max(1, int(fps * 0.5))  # Максимальный разрыв 0.5 секунды

            for frame_idx in range(n_frames):
                frame_data = frames_data[frame_idx]

                class_present = any(
                    obj["class_id"] == class_id for obj in frame_data["objects"]
                )

                if class_present and current_start is None:
                    # Начало нового интервала
                    current_start = frame_idx
                    gap_counter = 0
                elif not class_present and current_start is not None:
                    # Увеличиваем счетчик пропусков
                    gap_counter += 1

                    # Если пропуск слишком длинный, завершаем интервал
                    if gap_counter > max_gap_frames:
                        start_time = current_start / fps
                        end_time = (frame_idx - gap_counter) / fps

                        if (end_time - start_time) >= 0.1:  # Минимум 0.1 секунды
                            interval = TimeInterval(
                                start_time=start_time,
                                end_time=end_time,
                                class_id=class_id,
                                class_name=self.class_names[class_id]
                            )
                            intervals[class_id].append(interval)

                        current_start = None
                        gap_counter = 0
                elif class_present and current_start is not None:
                    # Сбрасываем счетчик пропусков при повторном обнаружении
                    gap_counter = 0

            # Обработка интервала, который продолжается до конца видео
            if current_start is not None:
                start_time = current_start / fps
                end_time = n_frames / fps

                if (end_time - start_time) >= 0.1:
                    interval = TimeInterval(
                        start_time=start_time,
                        end_time=end_time,
                        class_id=class_id,
                        class_name=self.class_names[class_id]
                    )
                    intervals[class_id].append(interval)

        return intervals

    def _generate_reports(self, intervals: Dict[int, List[TimeInterval]],
                          video_duration: float, output_dir: Path, frames_info: Dict):
        """Генерирует отчеты"""
        try:
            # JSON отчет
            json_data = self._create_json_report(intervals, video_duration, frames_info)
            json_path = output_dir / "timeline_data.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)

            print(f"📊 JSON отчет сохранен: {json_path}")

            # Текстовый отчет
            self._save_text_report(intervals, video_duration, output_dir, frames_info)

        except Exception as e:
            print(f"⚠️ Ошибка генерации отчетов: {e}")

    def _create_json_report(self, intervals: Dict[int, List[TimeInterval]],
                            video_duration: float, frames_info: Dict) -> Dict:
        """Создает JSON отчет"""
        report = {
            "video_info": {
                "duration_seconds": round(video_duration, 2),
                "duration_formatted": self._format_timestamp(video_duration)
            },
            "frames_info": frames_info,
            "classes": {},
            "statistics": {
                "total_classes": len(self.class_names),
                "total_intervals": 0,
                "total_presence_seconds": 0
            }
        }

        total_intervals = 0
        total_presence = 0

        for class_id, class_intervals in intervals.items():
            class_name = self.class_names[class_id]
            total_time = sum(interval.duration() for interval in class_intervals)
            percentage = (total_time / video_duration * 100) if video_duration > 0 else 0

            report["classes"][str(class_id)] = {
                "name": class_name,
                "interval_count": len(class_intervals),
                "total_presence_seconds": round(total_time, 2),
                "coverage_percentage": round(percentage, 1),
                "intervals": [
                    {
                        "start": round(interval.start_time, 2),
                        "end": round(interval.end_time, 2),
                        "duration": round(interval.duration(), 2),
                        "start_formatted": self._format_timestamp(interval.start_time),
                        "end_formatted": self._format_timestamp(interval.end_time)
                    }
                    for interval in class_intervals
                ]
            }

            total_intervals += len(class_intervals)
            total_presence += total_time

        report["statistics"]["total_intervals"] = total_intervals
        report["statistics"]["total_presence_seconds"] = round(total_presence, 2)

        return report

    def _save_text_report(self, intervals: Dict[int, List[TimeInterval]],
                          video_duration: float, output_dir: Path, frames_info: Dict):
        """Сохраняет текстовый отчет"""
        try:
            report_path = output_dir / "timeline_report.txt"

            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("=" * 70 + "\n")
                f.write("ОТЧЕТ ПО ДЕТЕКЦИИ ЧАСТЕЙ ВАГОНОВ\n")
                f.write("=" * 70 + "\n\n")

                f.write("📋 КЛАССИФИКАЦИЯ ОБЪЕКТОВ:\n")
                f.write("-" * 40 + "\n")
                for class_id, class_name in self.class_names.items():
                    f.write(f"  {class_id}: {class_name}\n")

                f.write(f"\n📹 ИНФОРМАЦИЯ О КАДРАХ:\n")
                f.write(f"  Сохранено кадров: {frames_info.get('saved_frames', 0)}\n")
                f.write(f"  Кадров с детекциями: {frames_info.get('frames_with_detections', 0)}\n")

                if 'detection_count_by_class' in frames_info:
                    detection_counts = frames_info['detection_count_by_class']
                    for class_id in self.class_names.keys():
                        count = detection_counts.get(class_id, 0)
                        f.write(f"  {self.class_names[class_id]}: {count} обнаружений\n")

                f.write(f"\n⏱️  ВРЕМЕННЫЕ ИНТЕРВАЛЫ:\n")
                f.write("=" * 70 + "\n")

                for class_id, class_name in self.class_names.items():
                    class_intervals = intervals.get(class_id, [])

                    f.write(f"\n{class_name.upper()}:\n")
                    f.write("-" * 40 + "\n")

                    if class_intervals:
                        total_time = sum(interval.duration() for interval in class_intervals)
                        percentage = (total_time / video_duration * 100) if video_duration > 0 else 0

                        f.write(f"  Всего интервалов: {len(class_intervals)}\n")
                        f.write(f"  Общее время присутствия: {total_time:.2f} сек ({percentage:.1f}% видео)\n\n")

                        if len(class_intervals) <= 10:
                            f.write("  Детальные интервалы:\n")
                            for i, interval in enumerate(class_intervals, 1):
                                start_str = self._format_timestamp(interval.start_time)
                                end_str = self._format_timestamp(interval.end_time)
                                duration = interval.duration()

                                f.write(f"    {i:2d}. {start_str} - {end_str} "
                                        f"(длительность: {duration:.2f} сек)\n")
                        else:
                            f.write(f"  (показано 10 из {len(class_intervals)} интервалов)\n")
                            for i, interval in enumerate(class_intervals[:10], 1):
                                start_str = self._format_timestamp(interval.start_time)
                                end_str = self._format_timestamp(interval.end_time)
                                duration = interval.duration()

                                f.write(f"    {i:2d}. {start_str} - {end_str} "
                                        f"(длительность: {duration:.2f} сек)\n")
                    else:
                        f.write("  ⚠️  Объекты не обнаружены\n")

            print(f"📄 Текстовый отчет сохранен: {report_path}")

        except Exception as e:
            print(f"⚠️ Ошибка сохранения текстового отчета: {e}")

    def _create_timeline_chart(self, intervals: Dict[int, List[TimeInterval]],
                               video_duration: float, output_dir: Path):
        """Создает график таймлайна"""
        try:
            fig, ax = plt.subplots(figsize=(14, 6), dpi=100)

            # Цвета для классов
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

            # Получаем список классов
            sorted_class_ids = sorted(self.class_names.keys())
            n_classes = len(sorted_class_ids)

            # Высота и позиции полос
            bar_height = 0.6
            y_positions = np.arange(n_classes)

            # Отрисовываем интервалы
            for i, class_id in enumerate(sorted_class_ids):
                class_color = colors[class_id % len(colors)]
                class_intervals = intervals.get(class_id, [])

                for interval in class_intervals:
                    ax.barh(
                        y_positions[i],
                        interval.duration(),
                        left=interval.start_time,
                        height=bar_height,
                        color=class_color,
                        edgecolor='black',
                        linewidth=1,
                        alpha=0.8
                    )

            # Настраиваем оси
            ax.set_yticks(y_positions)
            ax.set_yticklabels([self.class_names[cid] for cid in sorted_class_ids])
            ax.set_xlabel("Время (секунды)")
            ax.set_xlim(0, max(video_duration, 1))

            # Добавляем сетку
            ax.grid(True, axis='x', linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

            # Заголовок
            ax.set_title("Таймлайн детекции частей вагонов", fontsize=14, fontweight='bold', pad=20)

            # Сохраняем
            timeline_path = output_dir / "wagon_timeline.png"
            plt.tight_layout()
            plt.savefig(str(timeline_path), dpi=100, bbox_inches='tight')
            plt.close()

            print(f"📊 График таймлайна сохранен: {timeline_path}")

        except Exception as e:
            print(f"⚠️ Ошибка создания графика: {e}")

    def _create_html_report(self, output_dir: Path, intervals: Dict[int, List[TimeInterval]],
                            video_duration: float, frames_info: Dict):
        """Создает HTML отчет с кадрами"""
        try:
            html_path = output_dir / "detection_report.html"

            # Собираем информацию о кадрах
            frame_files = []
            frames_dir = output_dir / "detection_frames"
            if frames_dir.exists():
                for frame_file in sorted(frames_dir.glob("*.jpg")):
                    frame_files.append({
                        "path": str(frame_file.relative_to(output_dir)).replace("\\", "/"),
                        "name": frame_file.name
                    })

            # Статистика
            total_intervals = sum(len(intervals.get(cid, [])) for cid in self.class_names.keys())
            total_presence = sum(
                sum(interval.duration() for interval in intervals.get(cid, []))
                for cid in self.class_names.keys()
            )

            # Генерируем HTML
            html_content = self._generate_html_content(intervals, video_duration, frames_info, frame_files,
                                                       total_intervals, total_presence)

            with open(html_path, 'w', encoding='utf-8') as f:
                f.write(html_content)

            print(f"🌐 HTML отчет сохранен: {html_path}")

        except Exception as e:
            print(f"⚠️ Ошибка создания HTML отчета: {e}")

    def _generate_html_content(self, intervals, video_duration, frames_info, frame_files,
                               total_intervals, total_presence):
        """Генерирует HTML контент"""
        class_colors = {
            0: '#FF6B6B',  # side_frame
            1: '#4ECDC4',  # wheel
            2: '#45B7D1',  # axle_box
            3: '#96CEB4',  # spring_unit
        }

        # Подготавливаем список классов для HTML
        class_items_html = ""
        for class_id, class_name in self.class_names.items():
            class_intervals = intervals.get(class_id, [])
            total_time = sum(interval.duration() for interval in class_intervals)
            interval_count = len(class_intervals)

            class_items_html += f'''
            <div class="class-item">
                <div class="class-color" style="background-color: {class_colors.get(class_id, '#999')}"></div>
                <div>
                    <strong>{class_name}</strong> (ID: {class_id})<br>
                    <small>Интервалов: {interval_count} | Время: {total_time:.1f} сек</small>
                </div>
            </div>
            '''

        # Подготавливаем кадры для HTML
        frames_html = ""
        if frame_files:
            for frame in frame_files[:12]:  # Показываем первые 12 кадров
                frames_html += f'''
                <div class="frame-card">
                    <img src="{frame['path']}" alt="{frame['name']}" loading="lazy">
                    <div class="frame-info">
                        <div class="frame-title">{frame['name']}</div>
                        <small>Кадр с обнаружениями</small>
                    </div>
                </div>
                '''
        else:
            frames_html = '<p>Нет сохраненных кадров</p>'

        return f'''<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Отчет по детекции частей вагонов</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1400px; margin: 0 auto; }}
        .header {{ background: white; padding: 30px; border-radius: 10px; margin-bottom: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .stat-card {{ background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); text-align: center; }}
        .stat-value {{ font-size: 24px; font-weight: bold; color: #333; }}
        .stat-label {{ color: #666; font-size: 14px; margin-top: 5px; }}
        .frames-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; margin-top: 30px; }}
        .frame-card {{ background: white; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 10px rgba(0,0,0,0.1); transition: transform 0.3s; }}
        .frame-card:hover {{ transform: translateY(-5px); }}
        .frame-card img {{ width: 100%; height: 200px; object-fit: cover; }}
        .frame-info {{ padding: 15px; }}
        .frame-title {{ font-weight: bold; margin-bottom: 5px; }}
        .classes-section {{ background: white; padding: 20px; border-radius: 10px; margin: 20px 0; }}
        .class-item {{ display: flex; align-items: center; margin: 10px 0; padding: 10px; background: #f9f9f9; border-radius: 5px; }}
        .class-color {{ width: 20px; height: 20px; border-radius: 50%; margin-right: 10px; }}
        h1, h2 {{ color: #333; }}
        .timestamp {{ color: #666; font-size: 12px; }}
        .info-box {{ margin-top: 40px; padding: 20px; background: white; border-radius: 10px; }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🎯 Отчет по детекции частей вагонов</h1>
            <p>Анализ видео с использованием YOLO сегментации</p>
            <p class="timestamp">Сгенерировано: {datetime.now().strftime('%d.%m.%Y %H:%M')}</p>
        </div>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{video_duration:.1f} сек</div>
                <div class="stat-label">Длительность видео</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{total_intervals}</div>
                <div class="stat-label">Интервалов детекции</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{frames_info.get('saved_frames', 0)}</div>
                <div class="stat-label">Сохранено кадров</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{total_presence:.1f} сек</div>
                <div class="stat-label">Общее время детекции</div>
            </div>
        </div>

        <div class="classes-section">
            <h2>🎨 Классы объектов</h2>
            {class_items_html}
        </div>

        <h2>📸 Кадры с обнаружениями</h2>
        <div class="frames-grid">
            {frames_html}
        </div>

        <div class="info-box">
            <h3>📊 Дополнительная информация</h3>
            <p><strong>Всего кадров с детекциями:</strong> {frames_info.get('frames_with_detections', 0)}</p>
            <p><strong>Папка с кадрами:</strong> detection_frames/</p>
            <p><strong>Монтаж кадров:</strong> detection_montage.jpg</p>
            <p><strong>Данные в JSON:</strong> timeline_data.json</p>
            <p><strong>Текстовый отчет:</strong> timeline_report.txt</p>
            <p><strong>График таймлайна:</strong> wagon_timeline.png</p>
        </div>
    </div>
</body>
</html>'''

    def _format_timestamp(self, seconds: float) -> str:
        """Форматирует секунды в MM:SS.mmm"""
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes:02d}:{secs:06.3f}"


def main():
    """
    Основная функция для анализа видео
    """
    print("=" * 70)
    print("🎯 АНАЛИЗАТОР ДЕТЕКЦИИ ЧАСТЕЙ ВАГОНОВ С КАДРАМИ")
    print("=" * 70)

    # Пути
    project_root = Path("C:\\Users\\evgen\\Desktop\\yelov11")
    model_path = project_root / "wagon_fixed" / "exp2" / "weights" / "best.pt"

    # Проверяем модель
    if not model_path.exists():
        print(f"❌ Модель не найдена: {model_path}")
        print("Пожалуйста, обучите модель сначала.")
        return

    # Классы
    class_names = {
        0: "side_frame",
        1: "wheel",
        2: "axle_box",
        3: "spring_unit"
    }

    print(f"\n📋 КОНФИГУРАЦИЯ:")
    print(f"   Модель: {model_path}")
    print(f"   Классы: {list(class_names.values())}")

    # Создаем анализатор
    analyzer = WagonTimelineAnalyzer(str(model_path), class_names)

    # Запрашиваем видео
    print("\n🎬 УКАЖИТЕ ВИДЕО ДЛЯ АНАЛИЗА:")
    video_path = input("   Путь к видео: ").strip()

    if not video_path:
        # Поиск видео в текущей директории
        video_extensions = ['*.mp4', '*.mov', '*.avi', '*.mkv']
        found_videos = []
        for ext in video_extensions:
            found_videos.extend(list(project_root.glob(ext)))

        if found_videos:
            video_path = str(found_videos[0])
            print(f"   ⚠️  Использую найденное видео: {video_path}")
        else:
            print("   ❌ Видео не найдено в текущей директории")
            return

    if not Path(video_path).exists():
        print(f"❌ Видео не найдено: {video_path}")
        return

    # Создаем директорию для отчетов
    video_name = Path(video_path).stem
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = project_root / "detection_results" / f"{video_name}_{timestamp}"

    print(f"\n📁 Отчеты будут сохранены в: {output_dir}")

    # Настройки сохранения кадров
    print("\n📸 НАСТРОЙКИ СОХРАНЕНИЯ КАДРОВ:")
    print("   1. Все кадры (может быть много)")
    print("   2. Только кадры с детекциями")
    print("   3. Ключевые кадры (рекомендуется)")

    mode_choice = input("   Выберите режим (1/2/3, по умолчанию 3): ").strip()
    modes = {"1": "all", "2": "detected_only", "3": "keyframes"}
    frames_mode = modes.get(mode_choice, "keyframes")

    # Обрабатываем видео
    try:
        intervals, duration, frames_info = analyzer.process_video(
            video_path=str(video_path),
            output_dir=str(output_dir),
            save_frames=True,
            frames_mode=frames_mode
        )

        # Выводим результаты
        print("\n" + "=" * 70)
        print("📊 РЕЗУЛЬТАТЫ АНАЛИЗА:")
        print("=" * 70)

        print(f"\n🎯 СТАТИСТИКА ПО КАДРАМ:")
        print(f"   📸 Сохранено кадров: {frames_info.get('saved_frames', 0)}")
        print(f"   🎯 Кадров с детекциями: {frames_info.get('frames_with_detections', 0)}")

        print(f"\n📈 СТАТИСТИКА ПО КЛАССАМ:")
        for class_id, class_name in class_names.items():
            class_intervals = intervals.get(class_id, [])
            total_time = sum(interval.duration() for interval in class_intervals)
            pct = (total_time / duration * 100) if duration > 0 else 0

            print(f"   {class_name:12}: {len(class_intervals):3} интерв. | "
                  f"{total_time:6.1f} сек | {pct:5.1f}%")

        print(f"\n📁 СОЗДАННЫЕ ФАЙЛЫ:")
        for item in sorted(output_dir.glob("*")):
            if item.is_file():
                size_kb = item.stat().st_size / 1024
                print(f"   📄 {item.name} ({size_kb:.1f} KB)")

        print(f"\n✅ Анализ завершен!")
        print(f"📁 Полный отчет: {output_dir}")

        # Открываем HTML отчет
        html_path = output_dir / "detection_report.html"
        if html_path.exists():
            try:
                import webbrowser
                webbrowser.open(f"file://{html_path}")
                print(f"🌐 Открываю HTML отчет...")
            except:
                print(f"📋 HTML отчет: {html_path}")

    except Exception as e:
        print(f"❌ Ошибка при обработке видео: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":    main()