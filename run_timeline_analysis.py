#!/usr/bin/env python3
"""
Скрипт для запуска анализа таймлайна детекции частей вагонов
"""

import os
import sys
from pathlib import Path

# Добавляем текущую директорию в путь для импорта
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from video_timeline_analyzer import main

if __name__ == "__main__":
    print("🚂 АНАЛИЗАТОР ЧАСТЕЙ ВАГОНОВ - ЗАПУСК")
    print("=" * 50)

    # Проверяем наличие необходимых файлов
    project_root = Path("./")

    # Проверяем модель
    model_path = project_root / "wagon_fixed" / "exp4" / "weights" / "best.pt"
    if not model_path.exists():
        print(f"⚠️  Внимание: Модель не найдена по пути: {model_path}")
        print("\n📋 Пожалуйста, выполните следующие шаги:")
        print("1. Обучите модель используя команду:")
        print("   python learn_model.py")
        print("\n2. Или укажите правильный путь к модели в коде")
        print("\n3. Если модель еще не обучена, используйте команду:")
        print("   python train.py --data data_fixed/data.yaml --epochs 100 --imgsz 640")

        response = input("\nХотите продолжить с демо-данными? (y/n): ")
        if response.lower() != 'y':
            print("Завершение работы...")
            sys.exit(1)

    # Запускаем основной анализ
    main()

    # Инструкция
    print("\n" + "=" * 50)
    print("📋 КОМАНДЫ ДЛЯ БЫСТРОГО ЗАПУСКА:")
    print("=" * 50)
    print("\n1. Для анализа видео файла:")
    print("   python run_timeline_analysis.py")
    print("\n2. Для пакетной обработки нескольких видео:")
    print("   python batch_analyze.py")
    print("\n3. Для тестирования на изображениях:")
    print("   python test_on_images.py")