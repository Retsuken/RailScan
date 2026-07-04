#!/usr/bin/env python3
"""
Пакетная обработка нескольких видео файлов
"""

import os
import glob
from pathlib import Path
from video_timeline_analyzer import WagonTimelineAnalyzer


def batch_process_videos(video_pattern: str = "*.mp4"):
    """
    Обрабатывает несколько видео файлов
    """
    project_root = Path("C:/Users/evgen/Desktop/yolov3-master")
    model_path = project_root / "wagon_fixed" / "exp" / "weights" / "best.pt"

    # Определяем классы
    class_names = {
        0: "side_frame",
        1: "wheel",
        2: "axle_box",
        3: "spring_unit"
    }

    # Создаем анализатор
    analyzer = WagonTimelineAnalyzer(str(model_path), class_names)

    # Ищем видео файлы
    video_files = glob.glob(video_pattern)

    if not video_files:
        print(f"❌ Видео файлы не найдены по шаблону: {video_pattern}")
        print("Попробуйте указать другой путь, например: videos/*.mp4")
        return

    print(f"🎬 Найдено {len(video_files)} видео файлов:")
    for video in video_files:
        print(f"   • {os.path.basename(video)}")

    # Обрабатываем каждое видео
    results = []

    for video_path in video_files:
        print(f"\n{'=' * 60}")
        print(f"📹 Обрабатываю: {os.path.basename(video_path)}")
        print(f"{'=' * 60}")

        try:
            video_name = Path(video_path).stem
            output_dir = project_root / "timeline_reports" / video_name

            intervals, duration = analyzer.process_video(
                video_path=video_path,
                output_dir=str(output_dir)
            )

            # Собираем статистику
            total_intervals = sum(len(intervals.get(cid, [])) for cid in class_names.keys())
            total_presence = sum(
                sum(interval.duration() for interval in intervals.get(cid, []))
                for cid in class_names.keys()
            )

            results.append({
                "video": video_name,
                "duration": duration,
                "total_intervals": total_intervals,
                "total_presence": total_presence,
                "output_dir": output_dir
            })

            print(f"✅ Обработано успешно")

        except Exception as e:
            print(f"❌ Ошибка при обработке {video_path}: {e}")
            continue

    # Сводный отчет
    if results:
        print(f"\n{'=' * 60}")
        print("📊 СВОДНЫЙ ОТЧЕТ ПО ВСЕМ ВИДЕО")
        print(f"{'=' * 60}")

        for result in results:
            print(f"\n📹 {result['video']}:")
            print(f"   ⏱️  Длительность: {result['duration']:.1f} сек")
            print(f"   🎯 Интервалов: {result['total_intervals']}")
            print(f"   📊 Время детекции: {result['total_presence']:.1f} сек")

            if result['duration'] > 0:
                coverage = (result['total_presence'] / result['duration']) * 100
                print(f"   📈 Покрытие: {coverage:.1f}%")

            print(f"   📁 Отчет: {result['output_dir']}")

        # Создаем общий отчет
        create_summary_report(results, project_root)


def create_summary_report(results, project_root):
    """Создает общий отчет по всем видео"""
    summary_path = project_root / "timeline_reports" / "summary_report.txt"

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("СВОДНЫЙ ОТЧЕТ ПО АНАЛИЗУ ВИДЕО С ЧАСТЯМИ ВАГОНОВ\n")
        f.write("=" * 70 + "\n\n")

        f.write(f"Всего обработано видео: {len(results)}\n\n")

        for result in results:
            f.write(f"📹 {result['video']}:\n")
            f.write(f"   Длительность видео: {result['duration']:.1f} сек\n")
            f.write(f"   Обнаружено интервалов: {result['total_intervals']}\n")
            f.write(f"   Общее время детекции: {result['total_presence']:.1f} сек\n")

            if result['duration'] > 0:
                coverage = (result['total_presence'] / result['duration']) * 100
                f.write(f"   Покрытие видео: {coverage:.1f}%\n")

            f.write(f"   Путь к отчету: {result['output_dir']}\n")
            f.write("-" * 50 + "\n")

    print(f"\n📋 Сводный отчет сохранен: {summary_path}")


if __name__ == "__main__":
    print("🚂 ПАКЕТНЫЙ АНАЛИЗ ВИДЕО С ЧАСТЯМИ ВАГОНОВ")
    print("=" * 50)

    # Запрашиваем путь к видео
    video_path = input("Введите путь к видео файлам (например: videos/*.mp4): ").strip()

    if not video_path:
        video_path = "*.mp4"  # Текущая директория

    batch_process_videos(video_path)