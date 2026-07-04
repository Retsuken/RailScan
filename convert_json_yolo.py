import json
import os
import sys
from PIL import Image


def convert_json_to_yolo(json_path, images_dir, output_labels_dir):
    """
    Конвертирует JSON в формат YOLO с автосозданием каталогов
    """
    try:
        # Загрузка JSON
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"✓ JSON загружен: {json_path}")

    except FileNotFoundError:
        print(f"✗ Ошибка: Файл {json_path} не найден")
        return False
    except json.JSONDecodeError as e:
        print(f"✗ Ошибка: Некорректный JSON: {e}")
        return False

    # сопоставление классов
    if 'classes' not in data:
        print("✗ Ошибка: В JSON отсутствует список классов 'classes'")
        return False

    class_to_id = {name: idx for idx, name in enumerate(data['classes'])}
    print(f"✓ Сопоставление классов: {class_to_id}")

    # Создание каталог для разметок
    os.makedirs(output_labels_dir, exist_ok=True)
    print(f"✓ Каталог создан/проверен: {output_labels_dir}")

    # Обработка каждого изображения
    successful = 0
    skipped = 0
    errors = 0

    if 'images' not in data:
        print("✗ Ошибка: В JSON отсутствует список изображений 'images'")
        return False

    for img_info in data['images']:
        try:
            # Проверка структуры данных
            if 'name' not in img_info:
                print(f"⚠ Предупреждение: У изображения отсутствует имя. Пропускаю.")
                skipped += 1
                continue

            img_name = img_info['name']

            # Полный путь к изображению
            img_path = os.path.join(images_dir, img_name)

            # Проверка, существует ли изображение
            if not os.path.exists(img_path):
                print(f"⚠ Предупреждение: Изображение {img_path} не найдено. Пропускаю.")
                skipped += 1
                continue

            # Получаем размеры изображения
            with Image.open(img_path) as img:
                img_w, img_h = img.size

            # Получаем аннотации - с обработкой разных форматов
            annotations = img_info.get('annotations')
            boxes = []

            if isinstance(annotations, dict):
                # Формат 1: annotations - словарь с ключом 'boxes'
                boxes = annotations.get('boxes', [])
            elif isinstance(annotations, list):
                # Формат 2: annotations - список
                if annotations and isinstance(annotations[0], dict) and 'boxes' in annotations[0]:
                    # Вложенная структура
                    boxes = annotations[0].get('boxes', [])
                elif annotations:
                    # Прямой список боксов
                    boxes = annotations
            elif annotations is None:
                # Аннотаций нет
                boxes = []

            # Создаем имя файла для разметки
            base_name = os.path.splitext(img_name)[0]
            label_path = os.path.join(output_labels_dir, f"{base_name}.txt")

            # Записываем разметку
            with open(label_path, 'w', encoding='utf-8') as label_file:
                if not boxes:
                    # Пустой файл для изображений без разметки
                    pass

                for box in boxes:
                    # Проверяем формат бокса
                    if not all(key in box for key in ['x1', 'y1', 'x2', 'y2', 'class']):
                        print(f"⚠ Предупреждение: Некорректный формат бокса в {img_name}")
                        continue

                    # Получаем ID класса
                    class_name = box['class']
                    if class_name not in class_to_id:
                        print(f"⚠ Предупреждение: Неизвестный класс '{class_name}' в {img_name}")
                        continue

                    class_id = class_to_id[class_name]

                    # Извлекаем координаты
                    x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']

                    # Конвертируем в формат YOLO
                    x_center = (x1 + x2) / 2.0 / img_w
                    y_center = (y1 + y2) / 2.0 / img_h
                    width = (x2 - x1) / img_w
                    height = (y2 - y1) / img_h

                    # Проверяем валидность координат
                    if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
                        print(
                            f"⚠ Предупреждение: Некорректные координаты в {img_name}: {x_center}, {y_center}, {width}, {height}")
                        continue

                    # Записываем строку
                    label_file.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

            successful += 1
            if successful % 10 == 0:
                print(f"  Обработано: {successful} изображений...")

        except Exception as e:
            errors += 1
            print(f"✗ Ошибка при обработке {img_info.get('name', 'unknown')}: {e}")
            import traceback
            traceback.print_exc()

    # 5. Создаем файл data.yaml для YOLO
    yaml_path = os.path.join(os.path.dirname(output_labels_dir), 'data.yaml')
    try:
        with open(yaml_path, 'w', encoding='utf-8') as f:
            f.write(f"# YOLO dataset configuration\n")
            f.write(f"path: {os.path.abspath(os.path.dirname(output_labels_dir))}\n")
            f.write(f"train: ../images/train  # измените на ваш путь\n")
            f.write(f"val: ../images/val      # измените на ваш путь\n")
            f.write(f"test:                   # опционально\n\n")
            f.write(f"# Classes\n")
            f.write(f"nc: {len(data['classes'])}\n")
            f.write(f"names: {data['classes']}\n")
        print(f"✓ Конфигурационный файл создан: {yaml_path}")
    except Exception as e:
        print(f"⚠ Не удалось создать data.yaml: {e}")

    print(f"\n{'=' * 50}")
    print(f"Итог конвертации:")
    print(f"  ✓ Успешно: {successful}")
    print(f"  ⚠ Пропущено: {skipped}")
    print(f"  ✗ Ошибок: {errors}")
    print(f"{'=' * 50}")

    if successful > 0:
        print(f"\nСледующие шаги:")
        print(f"1. Разделите изображения и .txt файлы на train/val (80%/20%)")
        print(f"2. Создайте структуру папок:")
        print(f"   dataset/")
        print(f"   ├── images/")
        print(f"   │   ├── train/")
        print(f"   │   └── val/")
        print(f"   └── labels/")
        print(f"       ├── train/")
        print(f"       └── val/")
        print(f"3. Обновите пути в {yaml_path}")
        print(f"4. Начните тренировку: yolo train data={yaml_path} model=yolo11n.pt")
        return True
    else:
        print("✗ Не удалось обработать ни одного изображения")
        return False


if __name__ == "__main__":
    # Конфигурация
    JSON_FILE = "ваш_файл.json"  # Укажите путь к вашему JSON
    IMAGES_DIR = "images"  # Папка с изображениями
    OUTPUT_DIR = "labels"  # Папка для YOLO разметки

    # Запуск конвертации
    print(f"Начинаю конвертацию...")
    print(f"JSON: {JSON_FILE}")
    print(f"Изображения: {IMAGES_DIR}")
    print(f"Выходная папка: {OUTPUT_DIR}")
    print(f"{'=' * 50}")

    success = convert_json_to_yolo(JSON_FILE, IMAGES_DIR, OUTPUT_DIR)

    if success:
        print(f"\n✓ Конвертация завершена успешно!")
    else:
        print(f"\n✗ Конвертация завершена с ошибками")
        sys.exit(1)