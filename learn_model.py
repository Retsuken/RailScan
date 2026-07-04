from ultralytics import YOLO

# Загружаем сегментационную модель
model = YOLO('yolo11n-seg.pt')  # или 'yolo11s-seg.pt', 'yolo11m-seg.pt' и т.д.

# Проверяем данные
model.info()  # информация о модели

# Обучаем
results = model.train(
    data='data_fixed/data.yaml',  # путь к конфигу
    epochs=100,
    imgsz=640,
    batch=4,
    workers=0,
    patience=20,
    save=True,
    project='wagon_fixed',
    name='exp',
    verbose=True,
    # Опциональные параметры:
    optimizer='AdamW',  # оптимизатор
    lr0=0.01,  # начальная скорость обучения
    augment=True,  # аугментация
    save_period=10,  # сохранять чекпоинты каждые 10 эпох

)