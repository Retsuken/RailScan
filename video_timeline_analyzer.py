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


# Настраиваем русские шрифты
def setup_russian_font():
    """Настройка русских шрифтов для matplotlib"""
    try:
        # Пробуем найти стандартные шрифты
        font_dirs = ['/usr/share/fonts', '/usr/local/share/fonts',
                     'C:/Windows/Fonts', 'C:/Users/User/AppData/Local/Microsoft/Windows/Fonts']
        font_files = font_manager.findSystemFonts(fontpaths=font_dirs)

        # Ищем Arial или аналоги
        russian_fonts = [f for f in font_files if any(name in f.lower() for name in
                                                      ['arial', 'dejavu', 'liberation', 'tahoma', 'verdana'])]

        if russian_fonts:
            font_prop = font_manager.FontProperties(fname=russian_fonts[0])
            plt.rcParams['font.family'] = font_prop.get_name()
        else:
            plt.rcParams['font.family'] = 'DejaVu Sans'

    except Exception as e:
        print(f"⚠️ Не удалось настроить русский шрифт: {e}")
        plt.rcParams['font.family'] = 'DejaVu Sans'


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


class WagonTimelineAnalyzer:
    """
    Анализатор таймлайна для детекции частей вагонов
    """

    def __init__(self, model_path: str, class_names: Dict[int, str]):
        """
        Args:
            model_path: путь к обученной модели YOLO
            class_names: словарь соответствия class_id -> class_name
        """
        self.model_path = model_path
        self.class_names = class_names
        self.model = None
        self._load_model()

    def _load_model(self):
        """Загружает модель YOLO"""
        try:
            print(f"🚀 Загружаю модель: {self.model_path}")
            self.model = YOLO(self.model_path)
            print(f"✅ Модель загружена успешно")
            print(f"📋 Классы модели: {self.class_names}")
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            raise

    def process_video(self, video_path: str, output_dir: str = "wagon_timeline_reports"):
        """
        Основная функция обработки видео

        Args:
            video_path: путь к видео файлу
            output_dir: директория для сохранения результатов
        """
        if not os.path.exists(video_path):
            print(f"❌ Видео файл не найден: {video_path}")
            return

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

        # Обрабатываем видео с помощью YOLO
        print("\n🎯 Обрабатываю видео с помощью YOLO...")
        results = self.model.predict(
            source=video_path,
            stream=True,  # Обрабатывать как поток для экономии памяти
            save=False,  # Не сохранять изображения
            verbose=False,  # Не выводить подробности
            conf=0.25,  # Порог уверенности
            iou=0.45,  # Порог IoU
            imgsz=640,  # Размер изображения
            max_det=100  # Максимальное количество детекций
        )

        # Собираем результаты по кадрам
        print("📊 Анализирую результаты детекции...")
        frames_data = []

        for frame_idx, result in enumerate(results):
            if frame_idx % 30 == 0:  # Прогресс каждые 30 кадров
                progress = (frame_idx / total_frames) * 100
                print(f"   📈 Обработано: {frame_idx}/{total_frames} кадров ({progress:.1f}%)")

            frame_data = self._analyze_frame(result, frame_idx, fps)
            frames_data.append(frame_data)

        print(f"✅ Обработано {len(frames_data)} кадров")

        # Создаем таймлайн интервалов
        intervals = self._create_timeline_intervals(frames_data, fps)

        # Генерируем отчеты
        self._generate_reports(intervals, video_duration, output_dir)

        # Визуализируем таймлайн
        visualizer = TimelineVisualizer()
        fig = visualizer.create_horizontal_timeline_chart(
            intervals=intervals,
            class_names=self.class_names,
            video_duration=video_duration,
            title=f"Таймлайн детекции частей вагонов: {os.path.basename(video_path)}",
            save_path=os.path.join(output_dir, "wagon_timeline.png"),

        )

        # Сохраняем текстовый отчет
        self._save_text_report(intervals, video_duration, fps, output_dir)

        return intervals, video_duration

    def _analyze_frame(self, result, frame_idx: int, fps: float) -> Dict:
        """
        Анализирует один кадр и извлекает информацию о детекциях

        Returns:
            Словарь с информацией о кадре
        """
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
        """
        Создает временные интервалы на основе данных кадров

        Args:
            frames_data: список данных по кадрам
            fps: кадров в секунду

        Returns:
            Словарь {class_id: список интервалов}
        """
        intervals = {class_id: [] for class_id in self.class_names.keys()}
        n_frames = len(frames_data)

        for class_id in self.class_names.keys():
            current_start = None
            gap_counter = 0
            max_gap_frames = int(fps * 0.5)  # Максимальный разрыв 0.5 секунды

            for frame_idx in range(n_frames):
                frame_data = frames_data[frame_idx]

                # Проверяем наличие класса в кадре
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
                          video_duration: float, output_dir: str):
        """Генерирует различные отчеты"""
        os.makedirs(output_dir, exist_ok=True)

        # JSON отчет
        json_data = self._create_json_report(intervals, video_duration)
        json_path = os.path.join(output_dir, "timeline_data.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)

        print(f"📊 JSON отчет сохранен: {json_path}")

    def _create_json_report(self, intervals: Dict[int, List[TimeInterval]],
                            video_duration: float) -> Dict:
        """Создает JSON отчет"""
        report = {
            "video_info": {
                "duration_seconds": video_duration,
                "duration_formatted": self._format_timestamp(video_duration)
            },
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
                "total_presence_seconds": total_time,
                "coverage_percentage": percentage,
                "intervals": [
                    {
                        "start": interval.start_time,
                        "end": interval.end_time,
                        "duration": interval.duration(),
                        "start_formatted": self._format_timestamp(interval.start_time),
                        "end_formatted": self._format_timestamp(interval.end_time)
                    }
                    for interval in class_intervals
                ]
            }

            total_intervals += len(class_intervals)
            total_presence += total_time

        report["statistics"]["total_intervals"] = total_intervals
        report["statistics"]["total_presence_seconds"] = total_presence

        return report

    def _save_text_report(self, intervals: Dict[int, List[TimeInterval]],
                          video_duration: float, fps: float, output_dir: str):
        """Сохраняет текстовый отчет"""
        report_path = os.path.join(output_dir, "timeline_report.txt")

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write("ОТЧЕТ ПО ДЕТЕКЦИИ ЧАСТЕЙ ВАГОНОВ\n")
            f.write("=" * 70 + "\n\n")

            f.write("📋 КЛАССИФИКАЦИЯ ОБЪЕКТОВ:\n")
            f.write("-" * 40 + "\n")
            for class_id, class_name in self.class_names.items():
                f.write(f"  {class_id}: {class_name}\n")

            f.write(f"\n📹 ПАРАМЕТРЫ ВИДЕО:\n")
            f.write(f"  Длительность: {video_duration:.2f} секунд\n")
            f.write(f"  FPS: {fps:.2f}\n")
            f.write(f"  Формат времени: MM:SS.mmm\n\n")

            f.write("⏱️  ВРЕМЕННЫЕ ИНТЕРВАЛЫ:\n")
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

                    f.write("  Детальные интервалы:\n")
                    for i, interval in enumerate(class_intervals, 1):
                        start_str = self._format_timestamp(interval.start_time)
                        end_str = self._format_timestamp(interval.end_time)
                        duration = interval.duration()

                        f.write(f"    {i:2d}. {start_str} - {end_str} "
                                f"(длительность: {duration:.2f} сек)\n")
                else:
                    f.write("  ⚠️  Объекты не обнаружены\n")

            # Сводная статистика
            f.write("\n" + "=" * 70 + "\n")
            f.write("📈 СВОДНАЯ СТАТИСТИКА:\n")
            f.write("-" * 40 + "\n")

            total_objects = sum(len(intervals.get(cid, [])) for cid in self.class_names.keys())
            total_presence_time = sum(
                sum(interval.duration() for interval in intervals.get(cid, []))
                for cid in self.class_names.keys()
            )

            f.write(f"Всего классов для детекции: {len(self.class_names)}\n")
            f.write(f"Всего обнаружено интервалов: {total_objects}\n")
            f.write(f"Общее время присутствия объектов: {total_presence_time:.2f} сек\n")

            if video_duration > 0:
                avg_coverage = (total_presence_time / video_duration) * 100
                f.write(f"Общее покрытие видео: {avg_coverage:.1f}%\n")

                # Статистика по классам
                f.write("\n📊 РАСПРЕДЕЛЕНИЕ ПО КЛАССАМ:\n")
                f.write("-" * 40 + "\n")

                for class_id, class_name in self.class_names.items():
                    class_intervals = intervals.get(class_id, [])
                    class_time = sum(interval.duration() for interval in class_intervals)
                    class_pct = (class_time / video_duration * 100) if video_duration > 0 else 0
                    avg_interval = class_time / len(class_intervals) if class_intervals else 0

                    f.write(f"{class_name:15} : {class_time:6.1f} сек | {class_pct:5.1f}% | "
                            f"{len(class_intervals):3} интерв. | ср.дл.: {avg_interval:.1f} сек\n")

        print(f"📄 Текстовый отчет сохранен: {report_path}")

    def _format_timestamp(self, seconds: float) -> str:
        """Форматирует секунды в MM:SS.mmm"""
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes:02d}:{secs:06.3f}"


class TimelineVisualizer:
    """
    Класс для визуализации временных интервалов
    """

    def __init__(self, figsize=(14, 6), dpi=100):
        self.figsize = figsize
        self.dpi = dpi
        self.color_palette = self._get_wagon_color_palette()

    def _get_wagon_color_palette(self) -> Dict[int, str]:
        """Цветовая палитра для частей вагонов"""
        return {
            0: '#FF6B6B',  # Красный - side_frame
            1: '#4ECDC4',  # Бирюзовый - wheel
            2: '#45B7D1',  # Голубой - axle_box
            3: '#96CEB4',  # Зеленый - spring_unit
            4: '#FFEAA7',  # Желтый (резерв)
            5: '#DDA0DD',  # Фиолетовый (резерв)
        }

    def get_color_for_class(self, class_id: int) -> str:
        """Получить цвет для класса"""
        return self.color_palette.get(class_id, '#808080')

    def create_horizontal_timeline_chart(self,
                                         intervals: Dict[int, List[TimeInterval]],
                                         class_names: Dict[int, str],
                                         video_duration: float,
                                         title: str = "Таймлайн детекции",
                                         save_path: Optional[str] = None,
                                         show_grid: bool = True) -> plt.Figure:
        """
        Создает горизонтальный разноцветный график таймлайна
        """
        # Создаем фигуру
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        # Получаем список классов
        sorted_class_ids = sorted(class_names.keys())
        n_classes = len(sorted_class_ids)

        # Высота и позиции полос
        bar_height = 0.6
        y_positions = np.arange(n_classes)

        # Отрисовываем интервалы
        for i, class_id in enumerate(sorted_class_ids):
            class_color = self.get_color_for_class(class_id)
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

                # Добавляем подпись с длительностью
                if interval.duration() > 0.5:
                    duration_text = f"{interval.duration():.1f}s"
                    text_x = interval.start_time + interval.duration() / 2
                    text_y = y_positions[i]

                    # Цвет текста в зависимости от яркости фона
                    color_rgb = class_color.lstrip('#')
                    r, g, b = tuple(int(color_rgb[i:i + 2], 16) for i in (0, 2, 4))
                    brightness = (r * 299 + g * 587 + b * 114) / 1000
                    text_color = 'white' if brightness < 128 else 'black'

                    ax.text(
                        text_x, text_y,
                        duration_text,
                        ha='center', va='center',
                        color=text_color,
                        fontsize=8,
                        fontweight='bold'
                    )

        # Настраиваем оси
        ax.set_yticks(y_positions)
        ax.set_yticklabels([class_names[cid] for cid in sorted_class_ids])
        ax.set_xlabel("Время (секунды)")
        ax.set_xlim(0, max(video_duration, 1))

        # Добавляем сетку
        if show_grid:
            ax.grid(True, axis='x', linestyle='--', alpha=0.3)
            ax.set_axisbelow(True)

        # Заголовок
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

        # Добавляем легенду
        handles = []
        for class_id in sorted_class_ids:
            if intervals.get(class_id):
                color = self.get_color_for_class(class_id)
                patch = mpatches.Patch(color=color, label=class_names[class_id], alpha=0.8)
                handles.append(patch)

        if handles:
            ax.legend(handles=handles, loc='upper right', bbox_to_anchor=(1.15, 1))

        # Сохраняем
        if save_path:
            plt.tight_layout()
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')

        return fig


def main():
    """
    Основная функция для анализа видео с частями вагонов
    """
    print("=" * 70)
    print("АНАЛИЗАТОР ТАЙМЛАЙНА ДЛЯ ДЕТЕКЦИИ ЧАСТЕЙ ВАГОНОВ")
    print("=" * 70)

    # Определяем пути
    project_root = Path("/home/evgen/yelov11/")
    model_path = project_root / "wagon_fixed" / "exp4" / "weights" / "best.pt"

    # Проверяем существование модели
    if not model_path.exists():
        print(f"❌ Модель не найдена: {model_path}")
        print("Пожалуйста, обучите модель сначала или укажите правильный путь.")
        return

    # Определяем классы
    class_names = {
        0: "side_frame",
        1: "wheel",
        2: "axle_box",
        3: "spring_unit"
    }

    print("\n📋 КОНФИГУРАЦИЯ ПРОЕКТА:")
    print(f"   📁 Проект: {project_root}")
    print(f"   🤖 Модель: {model_path}")
    print(f"   🏷️  Классы: {list(class_names.values())}")

    # Создаем анализатор
    analyzer = WagonTimelineAnalyzer(str(model_path), class_names)

    # Запрашиваем видео у пользователя
    print("\n🎬 УКАЖИТЕ ВИДЕО ДЛЯ АНАЛИЗА:")
    print("   (введите путь к видео файлу или нажмите Enter для тестового примера)")

    video_path = input("   Путь к видео: ").strip()

    if not video_path:
        # Используем тестовый пример
        video_path = project_root / "test_video.mp4"
        print(f"   ⚠️  Использую тестовый путь: {video_path}")

        # Создаем тестовое видео, если не существует
        if not video_path.exists():
            print("   ⚠️  Тестовое видео не найдено, создаю демо-данные...")
            create_demo_video(str(video_path))

    # Проверяем существование видео
    if not Path(video_path).exists():
        print(f"❌ Видео не найдено: {video_path}")
        print("Пожалуйста, укажите существующий видео файл.")
        return

    # Определяем директорию для отчетов
    video_name = Path(video_path).stem
    output_dir = project_root / "timeline_reports" / video_name

    print(f"\n📁 Отчеты будут сохранены в: {output_dir}")

    # Обрабатываем видео
    try:
        intervals, duration = analyzer.process_video(
            video_path=str(video_path),
            output_dir=str(output_dir)
        )

        # Выводим статистику
        print("\n" + "=" * 70)
        print("📊 ИТОГОВАЯ СТАТИСТИКА:")
        print("=" * 70)

        for class_id, class_name in class_names.items():
            class_intervals = intervals.get(class_id, [])
            total_time = sum(interval.duration() for interval in class_intervals)
            pct = (total_time / duration * 100) if duration > 0 else 0

            print(f"\n{class_name:12} :")
            print(f"  📅 Интервалов: {len(class_intervals)}")
            print(f"  ⏱️  Общее время: {total_time:.1f} сек")
            print(f"  📊 Покрытие видео: {pct:.1f}%")

            if class_intervals:
                avg_duration = total_time / len(class_intervals)
                print(f"  📈 Средняя длительность: {avg_duration:.1f} сек")

                # Временные диапазоны
                print("  🕐 Временные диапазоны:")
                for interval in class_intervals[:3]:  # Показываем первые 3
                    start = analyzer._format_timestamp(interval.start_time)
                    end = analyzer._format_timestamp(interval.end_time)
                    print(f"    • {start} - {end}")

                if len(class_intervals) > 3:
                    print(f"    • ... и еще {len(class_intervals) - 3} интервалов")

        # Общая статистика
        print("\n" + "-" * 70)
        total_intervals = sum(len(intervals.get(cid, [])) for cid in class_names.keys())
        total_presence = sum(
            sum(interval.duration() for interval in intervals.get(cid, []))
            for cid in class_names.keys()
        )

        print(f"📈 ОБЩАЯ СТАТИСТИКА:")
        print(f"  🎯 Всего интервалов: {total_intervals}")
        print(f"  ⏱️  Общее время детекции: {total_presence:.1f} сек")

        if duration > 0:
            overall_pct = (total_presence / duration) * 100
            print(f"  📊 Общее покрытие: {overall_pct:.1f}%")

        print("\n✅ Анализ завершен!")
        print(f"📁 Отчеты сохранены в: {output_dir}")

        # Открываем график
        try:
            timeline_path = output_dir / "wagon_timeline.png"
            if timeline_path.exists():
                import webbrowser
                webbrowser.open(str(timeline_path))
                print(f"🖼️  График открыт в просмотрщике изображений")
        except:
            pass

    except Exception as e:
        print(f"❌ Ошибка при обработке видео: {e}")
        import traceback
        traceback.print_exc()


def create_demo_video(output_path: str):
    """
    Создает демо-видео для тестирования
    """
    print("   Создаю демо-видео...")

    # Создаем простое видео с цветными прямоугольниками
    width, height = 640, 480
    fps = 30
    duration = 10  # секунд
    total_frames = fps * duration

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame_idx in range(total_frames):
        # Создаем черный кадр
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Добавляем движущиеся прямоугольники для имитации объектов
        time_pos = frame_idx / fps

        # side_frame - красный прямоугольник
        if 1.0 <= time_pos <= 4.0 or 6.0 <= time_pos <= 8.0:
            x = int(100 + 50 * np.sin(time_pos * 2))
            cv2.rectangle(frame, (x, 100), (x + 200, 150), (0, 0, 255), 2)

        # wheel - зеленые круги
        if 2.0 <= time_pos <= 5.0 or 7.0 <= time_pos <= 9.0:
            y = int(200 + 30 * np.cos(time_pos * 3))
            cv2.circle(frame, (300, y), 30, (0, 255, 0), -1)
            cv2.circle(frame, (400, y), 30, (0, 255, 0), -1)

        # axle_box - синий прямоугольник
        if 0.5 <= time_pos <= 3.5 or 4.5 <= time_pos <= 7.5:
            x = int(250 + 40 * np.sin(time_pos * 1.5))
            cv2.rectangle(frame, (x, 300), (x + 100, 350), (255, 0, 0), 2)

        # spring_unit - желтый прямоугольник
        if 3.0 <= time_pos <= 6.0 or 8.0 <= time_pos <= 9.5:
            x = int(350 + 60 * np.cos(time_pos * 2))
            cv2.rectangle(frame, (x, 250), (x + 150, 280), (0, 255, 255), 2)

        # Добавляем текст
        cv2.putText(frame, f"Demo Video - Frame: {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Time: {time_pos:.1f}s", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out.write(frame)

    out.release()
    print(f"   ✅ Демо-видео создано: {output_path}")


if __name__ == "__main__":
    main()