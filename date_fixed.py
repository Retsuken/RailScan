import os
import shutil
import random


def redistribute_data():
    """
    Правильно распределяет данные на train/val с разметкой
    """
    # Создаем новые папки
    os.makedirs('data_fixed/images/train', exist_ok=True)
    os.makedirs('data_fixed/images/val', exist_ok=True)
    os.makedirs('data_fixed/labels/train', exist_ok=True)
    os.makedirs('data_fixed/labels/val', exist_ok=True)

    # Получаем все изображения с разметкой
    labeled_images = []
    for label_file in os.listdir('labels/train'):
        if label_file.endswith('.txt'):
            base_name = os.path.splitext(label_file)[0]

            # Ищем соответствующее изображение
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                img_file = base_name + ext
                img_path_train = os.path.join('images/train', img_file)
                img_path_val = os.path.join('images/val', img_file)

                if os.path.exists(img_path_train):
                    labeled_images.append((img_path_train, label_file))
                    break
                elif os.path.exists(img_path_val):
                    labeled_images.append((img_path_val, label_file))
                    break

    print(f"Всего размеченных изображений: {len(labeled_images)}")

    # Перемешиваем и разделяем 80/20
    random.shuffle(labeled_images)
    split_idx = int(len(labeled_images) * 0.8)

    train_set = labeled_images[:split_idx]
    val_set = labeled_images[split_idx:]

    print(f"Train: {len(train_set)} изображений")
    print(f"Val: {len(val_set)} изображений")

    # Копируем train данные
    for img_path, label_file in train_set:
        # Копируем изображение
        img_name = os.path.basename(img_path)
        shutil.copy(img_path, f'data_fixed/images/train/{img_name}')

        # Копируем разметку
        label_src = os.path.join('labels/train', label_file)
        shutil.copy(label_src, f'data_fixed/labels/train/{label_file}')

    # Копируем val данные
    for img_path, label_file in val_set:
        # Копируем изображение
        img_name = os.path.basename(img_path)
        shutil.copy(img_path, f'data_fixed/images/val/{img_name}')

        # Копируем разметку
        label_src = os.path.join('labels/train', label_file)
        shutil.copy(label_src, f'data_fixed/labels/val/{label_file}')

    # Создаем data.yaml
    yaml_content = f"""path: {os.path.abspath('data_fixed')}
train: images/train
val: images/val
nc: 4
names: ['side_frame', 'wheel', 'axle_box', 'spring_unit']
"""

    with open('data_fixed/data.yaml', 'w') as f:
        f.write(yaml_content)

    print("\n✅ Структура исправлена!")
    print(f"📁 Новая папка: data_fixed")
    print(f"📊 Train: {len(os.listdir('data_fixed/images/train'))} изображений")
    print(f"📊 Val: {len(os.listdir('data_fixed/images/val'))} изображений")


# Запускаем
redistribute_data()