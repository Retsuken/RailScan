from ultralytics import YOLO
import os
import pandas as pd
from datetime import datetime
import base64
import shutil
from pathlib import Path
import numpy as np
import torch


def copy_images_to_report_folder(results, report_folder):
    """Копирует обработанные изображения в папку отчета"""
    images_folder = os.path.join(report_folder, 'images')
    os.makedirs(images_folder, exist_ok=True)

    for i, result in enumerate(results):
        if hasattr(result, 'save_dir') and result.save_dir:
            img_name = os.path.basename(result.path)
            src_path = os.path.join(result.save_dir, img_name)
            dst_path = os.path.join(images_folder, img_name)

            if os.path.exists(src_path):
                try:
                    shutil.copy2(src_path, dst_path)
                    result.report_path = dst_path
                except Exception as e:
                    print(f"⚠️ Не удалось скопировать {img_name}: {e}")
                    result.report_path = None
            else:
                result.report_path = None

    return images_folder


def calculate_mask_stats(masks):
    """Рассчитывает статистику масок"""
    if masks is None:
        return []

    stats = []
    for mask in masks:
        if hasattr(mask, 'xy') and mask.xy:  # полигоны сегментации
            polygons = mask.xy
            area_pixels = 0
            for polygon in polygons:
                if len(polygon) >= 3:
                    x = polygon[:, 0]
                    y = polygon[:, 1]
                    area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
                    area_pixels += area

            num_vertices = sum(len(polygon) for polygon in polygons)

            stats.append({
                'area': area_pixels,
                'num_polygons': len(polygons),
                'num_vertices': num_vertices,
                'polygons': polygons
            })
    return stats


def generate_html_report(results, source_path, output_dir='segmentation_report'):
    """Генерирует автономный HTML отчет для сегментации"""

    # Создаем папку для отчета
    os.makedirs(output_dir, exist_ok=True)

    # Копируем изображения в папку отчета
    print("📸 Копирую обработанные изображения...")
    images_folder = copy_images_to_report_folder(results, output_dir)

    # Собираем статистику
    total_images = len(results)
    total_objects = 0
    total_masks = 0
    class_counts = {}
    confidence_stats = []
    mask_stats = {'total_area': 0, 'total_vertices': 0, 'total_polygons': 0}
    image_reports = []

    for i, result in enumerate(results):
        img_name = os.path.basename(result.path)
        img_report = {
            'name': img_name,
            'path': result.path,
            'objects_found': 0,
            'masks_found': 0,
            'objects': [],
            'image_path': "",
            'id': f"img_{i}"  # Добавляем уникальный ID для каждого изображения
        }

        # Путь к скопированному изображению
        if hasattr(result, 'report_path') and result.report_path:
            img_report['image_path'] = os.path.join('images', img_name)
        else:
            # Пробуем найти в исходной папке
            original_path = result.path
            if os.path.exists(original_path):
                img_report['image_path'] = original_path

        if hasattr(result, 'boxes') and result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            confidences = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)
            class_names = result.names

            img_report['objects_found'] = len(boxes)
            total_objects += len(boxes)

            for box_idx, (box, cls_id, conf) in enumerate(zip(boxes, class_ids, confidences)):
                class_name = class_names[cls_id]
                confidence_stats.append(conf)

                if class_name in class_counts:
                    class_counts[class_name] += 1
                else:
                    class_counts[class_name] = 1

                # Получаем информацию о маске, если есть
                mask_info = None
                if hasattr(result, 'masks') and result.masks is not None and box_idx < len(result.masks):
                    mask = result.masks[box_idx]
                    mask_stats_list = calculate_mask_stats([mask])
                    if mask_stats_list:
                        mask_info = mask_stats_list[0]
                        total_masks += 1
                        mask_stats['total_area'] += mask_info['area']
                        mask_stats['total_vertices'] += mask_info['num_vertices']
                        mask_stats['total_polygons'] += mask_info['num_polygons']

                img_report['objects'].append({
                    'class': class_name,
                    'confidence': float(conf),
                    'x1': float(box[0]),
                    'y1': float(box[1]),
                    'x2': float(box[2]),
                    'y2': float(box[3]),
                    'mask': mask_info
                })

                if mask_info:
                    img_report['masks_found'] += 1

        image_reports.append(img_report)

    # Генерируем уникальные цвета для классов
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8', '#F7DC6F']
    class_colors = {}
    for i, class_name in enumerate(class_counts.keys()):
        class_colors[class_name] = colors[i % len(colors)]

    # Создаем HTML с встроенными стилями и шрифтами
    html_content = generate_html_template(total_images, total_objects, total_masks,
                                          class_counts, confidence_stats, mask_stats,
                                          image_reports, class_colors, source_path)

    # Сохраняем HTML файл
    html_file = os.path.join(output_dir, 'segmentation_report.html')
    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_content)

    return html_file


def generate_html_template(total_images, total_objects, total_masks, class_counts,
                           confidence_stats, mask_stats, image_reports, class_colors, source_path):
    """Генерирует HTML шаблон для сегментации"""

    # Расчет средней уверенности
    avg_confidence = sum(confidence_stats) / len(confidence_stats) if confidence_stats else 0
    avg_area = mask_stats['total_area'] / total_masks if total_masks > 0 else 0
    avg_vertices = mask_stats['total_vertices'] / total_masks if total_masks > 0 else 0

    # Форматируем распределение классов
    class_distribution_html = ""
    for class_name, count in class_counts.items():
        percentage = (count / total_objects * 100) if total_objects > 0 else 0
        class_distribution_html += f'''
            <div class="class-item">
                <div class="class-name">
                    <span class="class-color" style="background-color: {class_colors.get(class_name, '#2563eb')}"></span>
                    {class_name}
                </div>
                <div class="class-stats">
                    <span class="class-count">{count}</span>
                    <span class="class-percentage">({percentage:.1f}%)</span>
                </div>
            </div>'''

    # Статистика масок
    mask_stats_html = f'''
        <div class="stats-grid">
            <div class="stat-card fade-in">
                <div class="stat-icon">🔲</div>
                <div class="stat-value">{total_masks}</div>
                <div class="stat-label">Масок создано</div>
            </div>
            <div class="stat-card fade-in">
                <div class="stat-icon">📐</div>
                <div class="stat-value">{mask_stats['total_polygons']}</div>
                <div class="stat-label">Всего полигонов</div>
            </div>
            <div class="stat-card fade-in">
                <div class="stat-icon">📍</div>
                <div class="stat-value">{mask_stats['total_vertices']}</div>
                <div class="stat-label">Всего вершин</div>
            </div>
            <div class="stat-card fade-in">
                <div class="stat-icon">📏</div>
                <div class="stat-value">{mask_stats['total_area']:.0f}</div>
                <div class="stat-label">Общая площадь (px)</div>
            </div>
        </div>'''

    # Форматируем изображения
    images_html = ""
    for i, img_report in enumerate(image_reports):
        if img_report['objects_found'] > 0:
            # Ограничиваем показ объектов до 3, остальные скрываем
            visible_objects = img_report['objects'][:3]
            hidden_objects = img_report['objects'][3:]
            hidden_count = len(hidden_objects)

            objects_table = ""
            for obj in visible_objects:
                confidence_width = obj['confidence'] * 100

                # Информация о маске - упрощенная версия
                mask_info = ""
                if obj.get('mask'):
                    mask_data = obj['mask']
                    mask_info = f'''<div class="mask-info">
                            <div class="mask-stats">
                                <span class="mask-stat">Площадь: {mask_data['area']:.0f} px</span>
                            </div>
                        </div>'''
                else:
                    mask_info = '<div class="mask-info">—</div>'

                objects_table += f'''
                    <tr>
                        <td>
                            <span class="class-dot" style="background-color: {class_colors.get(obj['class'], '#2563eb')}"></span>
                            {obj['class']}
                        </td>
                        <td>
                            <div class="confidence-container">
                                <div class="confidence-value">{obj['confidence']:.1%}</div>
                                <div class="confidence-bar">
                                    <div class="confidence-fill" style="width: {confidence_width}%"></div>
                                </div>
                            </div>
                        </td>
                    </tr>'''

            # Кнопка показать все если есть скрытые объекты
            show_all_button = ""
            if hidden_count > 0:
                show_all_button = f'''
                <div class="show-all-container">
                    <button class="show-all-btn" onclick="toggleAllObjects('{img_report['id']}')">
                        Показать все ({hidden_count} скрыто)
                    </button>
                </div>
                '''

                # Добавляем скрытые строки
                hidden_rows = ""
                for obj in hidden_objects:
                    confidence_width = obj['confidence'] * 100
                    mask_info = ""
                    if obj.get('mask'):
                        mask_data = obj['mask']
                        mask_info = f'''<div class="mask-info">
                                <div class="mask-stats">
                                    <span class="mask-stat">Площадь: {mask_data['area']:.0f} px</span>
                                </div>
                            </div>'''
                    else:
                        mask_info = '<div class="mask-info">—</div>'

                    hidden_rows += f'''
                    <tr class="hidden-object">
                        <td>
                            <span class="class-dot" style="background-color: {class_colors.get(obj['class'], '#2563eb')}"></span>
                            {obj['class']}
                        </td>
                        <td>
                            <div class="confidence-container">
                                <div class="confidence-value">{obj['confidence']:.1%}</div>
                                <div class="confidence-bar">
                                    <div class="confidence-fill" style="width: {confidence_width}%"></div>
                                </div>
                            </div>
                        </td>
                    </tr>'''

                objects_table += f'''
                <tbody class="hidden-objects" id="{img_report['id']}_hidden" style="display: none;">
                    {hidden_rows}
                </tbody>'''

            image_card = f'''
                <div class="image-card" id="{img_report['id']}">
                    <div class="image-container">
                        <img src="{img_report['image_path'] if img_report['image_path'] else ''}" 
                             class="detected-image" 
                             alt="{img_report['name']}"
                             onerror="this.style.display='none'; this.parentElement.innerHTML='<div class=\'image-error\'>Изображение не загружено</div>'">
                        <div class="image-overlay" onclick="openFullscreenImage('{img_report['image_path'] if img_report['image_path'] else ''}', '{img_report['name'].replace("'", "\\'")}')">
                            <span class="zoom-icon">🔍</span>
                        </div>
                    </div>
                    <div class="image-info">
                        <div class="image-header">
                            <div class="image-name">{img_report['name']}</div>
                            <div class="objects-count">
                                🎯 {img_report['objects_found']} объектов<br>
                                🔲 {img_report['masks_found']} масок
                            </div>
                        </div>
                        <div class="objects-table-container">
                            <table class="objects-table">
                                <thead>
                                    <tr>
                                        <th>Класс</th>
                                        <th>Уверенность</th>
                                    </tr>
                                </thead>
                                <tbody>
                                    {objects_table}
                                </tbody>
                            </table>
                            {show_all_button}
                        </div>
                    </div>
                </div>'''
        else:
            image_card = f'''
                <div class="image-card" id="{img_report['id']}">
                    <div class="image-container">
                        <img src="{img_report['image_path'] if img_report['image_path'] else ''}" 
                             class="detected-image" 
                             alt="{img_report['name']}"
                             onerror="this.style.display='none'; this.parentElement.innerHTML='<div class=\'image-error\'>Изображение не загружено</div>'">
                        <div class="image-overlay" onclick="openFullscreenImage('{img_report['image_path'] if img_report['image_path'] else ''}', '{img_report['name'].replace("'", "\\'")}')">
                            <span class="zoom-icon">🔍</span>
                        </div>
                    </div>
                    <div class="image-info">
                        <div class="image-header">
                            <div class="image-name">{img_report['name']}</div>
                            <div class="objects-count" style="background-color: #e74c3c;">❌ Объекты не найдены</div>
                        </div>
                    </div>
                </div>'''

        images_html += image_card

    return f'''<!DOCTYPE html>
    <html lang="ru">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Отчет по сегментации - Wagon Parts</title>
        <style>
            /* Базовые стили */
            * {{
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }}

            body {{
                font-family: Arial, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                padding: 20px;
            }}

            .container {{
                max-width: 1600px;
                margin: 0 auto;
            }}

            /* Заголовок */
            .header {{
                background: white;
                border-radius: 15px;
                padding: 30px;
                margin-bottom: 30px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.1);
                animation: slideDown 0.5s ease;
            }}

            .header h1 {{
                color: #2c3e50;
                font-size: 28px;
                margin-bottom: 15px;
                display: flex;
                align-items: center;
                gap: 15px;
            }}

            .header h1:before {{
                content: "🔲";
                font-size: 32px;
            }}

            .header-meta {{
                display: flex;
                gap: 30px;
                color: #7f8c8d;
                font-size: 14px;
                flex-wrap: wrap;
            }}

            .header-meta div {{
                display: flex;
                align-items: center;
                gap: 8px;
            }}

            /* Статистика */
            .stats-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                gap: 20px;
                margin-bottom: 30px;
            }}

            .stat-card {{
                background: white;
                border-radius: 15px;
                padding: 25px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.08);
                transition: transform 0.3s ease, box-shadow 0.3s ease;
                cursor: pointer;
            }}

            .stat-card:hover {{
                transform: translateY(-5px);
                box-shadow: 0 15px 30px rgba(0,0,0,0.15);
            }}

            .stat-icon {{
                font-size: 40px;
                margin-bottom: 15px;
            }}

            .stat-value {{
                font-size: 36px;
                font-weight: bold;
                color: #2c3e50;
                margin-bottom: 5px;
            }}

            .stat-label {{
                color: #7f8c8d;
                font-size: 14px;
                text-transform: uppercase;
                letter-spacing: 1px;
            }}

            /* Распределение классов */
            .class-distribution {{
                background: white;
                border-radius: 15px;
                padding: 25px;
                margin-bottom: 30px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            }}

            .distribution-header {{
                display: flex;
                align-items: center;
                gap: 10px;
                margin-bottom: 20px;
                color: #2c3e50;
            }}

            .distribution-header:before {{
                content: "🏷️";
                font-size: 24px;
            }}

            .class-item {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 12px 0;
                border-bottom: 1px solid #ecf0f1;
            }}

            .class-item:last-child {{
                border-bottom: none;
            }}

            .class-name {{
                display: flex;
                align-items: center;
                gap: 10px;
            }}

            .class-color {{
                width: 12px;
                height: 12px;
                border-radius: 50%;
                display: inline-block;
            }}

            .class-stats {{
                display: flex;
                align-items: center;
                gap: 10px;
            }}

            .class-count {{
                background: #3498db;
                color: white;
                padding: 4px 12px;
                border-radius: 20px;
                font-size: 14px;
                font-weight: bold;
            }}

            .class-percentage {{
                color: #7f8c8d;
                font-size: 14px;
                min-width: 50px;
            }}

            /* Изображения */
            .images-section {{
                background: white;
                border-radius: 15px;
                padding: 25px;
                box-shadow: 0 5px 15px rgba(0,0,0,0.08);
            }}

            .section-title {{
                display: flex;
                align-items: center;
                gap: 10px;
                margin-bottom: 25px;
                color: #2c3e50;
            }}

            .section-title:before {{
                content: "🖼️";
                font-size: 24px;
            }}

            .images-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fill, minmax(500px, 1fr));
                gap: 25px;
            }}

            .image-card {{
                background: #f8f9fa;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 3px 10px rgba(0,0,0,0.05);
                transition: transform 0.3s ease;
            }}

            .image-card:hover {{
                transform: translateY(-5px);
            }}

            .image-container {{
                position: relative;
                height: 250px;
                background: #e0e0e0;
                overflow: hidden;
            }}

            .detected-image {{
                width: 100%;
                height: 100%;
                object-fit: contain;
                transition: transform 0.5s ease;
            }}

            .image-container:hover .detected-image {{
                transform: scale(1.05);
            }}

            .image-overlay {{
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(0, 0, 0, 0.3);
                display: flex;
                align-items: center;
                justify-content: center;
                opacity: 0;
                transition: opacity 0.3s ease;
                cursor: pointer;
            }}

            .image-container:hover .image-overlay {{
                opacity: 1;
            }}

            .zoom-icon {{
                font-size: 40px;
                color: white;
                background: rgba(0, 0, 0, 0.5);
                border-radius: 50%;
                width: 60px;
                height: 60px;
                display: flex;
                align-items: center;
                justify-content: center;
            }}

            .image-error {{
                display: flex;
                align-items: center;
                justify-content: center;
                height: 100%;
                color: #7f8c8d;
                font-size: 14px;
            }}

            .image-info {{
                padding: 20px;
            }}

            .image-header {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 15px;
            }}

            .image-name {{
                font-weight: bold;
                color: #2c3e50;
                font-size: 16px;
                max-width: 60%;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
            }}

            .objects-count {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 8px 15px;
                border-radius: 20px;
                font-size: 12px;
                font-weight: bold;
                text-align: center;
                line-height: 1.4;
            }}

            /* Таблица объектов */
            .objects-table-container {{
                max-height: 200px;
                overflow-y: auto;
                border: 1px solid #e0e0e0;
                border-radius: 8px;
                padding: 10px;
                background: white;
            }}

            .objects-table {{
                width: 100%;
                border-collapse: collapse;
                font-size: 12px;
            }}

            .objects-table th {{
                background: #f1f2f6;
                color: #7f8c8d;
                font-weight: 600;
                padding: 8px;
                text-align: left;
                border-bottom: 2px solid #dfe4ea;
                position: sticky;
                top: 0;
                z-index: 10;
            }}

            .objects-table td {{
                padding: 8px;
                border-bottom: 1px solid #f1f2f6;
                vertical-align: middle;
            }}

            .class-dot {{
                width: 8px;
                height: 8px;
                border-radius: 50%;
                display: inline-block;
                margin-right: 8px;
            }}

            .confidence-container {{
                display: flex;
                align-items: center;
                gap: 10px;
            }}

            .confidence-value {{
                min-width: 40px;
                font-weight: bold;
                color: #2c3e50;
                font-size: 11px;
            }}

            .confidence-bar {{
                flex-grow: 1;
                height: 6px;
                background: #ecf0f1;
                border-radius: 3px;
                overflow: hidden;
            }}

            .confidence-fill {{
                height: 100%;
                background: linear-gradient(90deg, #2ecc71, #27ae60);
                border-radius: 3px;
                transition: width 1s ease;
            }}

            .show-all-container {{
                margin-top: 10px;
                text-align: center;
            }}

            .show-all-btn {{
                background: #3498db;
                color: white;
                border: none;
                padding: 6px 12px;
                border-radius: 4px;
                font-size: 12px;
                cursor: pointer;
                transition: background 0.3s ease;
            }}

            .show-all-btn:hover {{
                background: #2980b9;
            }}

            /* Модальное окно для полного экрана */
            .fullscreen-modal {{
                display: none;
                position: fixed;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background: rgba(0, 0, 0, 0.95);
                z-index: 1000;
                justify-content: center;
                align-items: center;
                opacity: 0;
                transition: opacity 0.3s ease;
            }}

            .fullscreen-modal.active {{
                display: flex;
                opacity: 1;
            }}

            .fullscreen-image {{
                max-width: 95%;
                max-height: 95%;
                object-fit: contain;
                transform: scale(0.9);
                transition: transform 0.3s ease;
            }}

            .fullscreen-modal.active .fullscreen-image {{
                transform: scale(1);
            }}

            .modal-close {{
                position: absolute;
                top: 20px;
                right: 20px;
                background: rgba(0, 0, 0, 0.7);
                color: white;
                border: none;
                font-size: 24px;
                width: 50px;
                height: 50px;
                border-radius: 50%;
                cursor: pointer;
                display: flex;
                align-items: center;
                justify-content: center;
                transition: background 0.3s ease;
                z-index: 1001;
            }}

            .modal-close:hover {{
                background: rgba(255, 0, 0, 0.7);
            }}

            .image-title {{
                position: absolute;
                bottom: 20px;
                left: 0;
                width: 100%;
                text-align: center;
                color: white;
                font-size: 18px;
                padding: 10px;
                background: rgba(0, 0, 0, 0.5);
            }}

            /* Пустое состояние */
            .empty-state {{
                text-align: center;
                padding: 60px 20px;
                color: #95a5a6;
            }}

            .empty-state:before {{
                content: "🔍";
                font-size: 60px;
                display: block;
                margin-bottom: 20px;
                opacity: 0.5;
            }}

            /* Подвал */
            .footer {{
                text-align: center;
                padding: 30px;
                color: white;
                margin-top: 30px;
                opacity: 0.9;
                font-size: 14px;
            }}

            /* Анимации */
            @keyframes slideDown {{
                from {{
                    opacity: 0;
                    transform: translateY(-20px);
                }}
                to {{
                    opacity: 1;
                    transform: translateY(0);
                }}
            }}

            @keyframes fadeIn {{
                from {{ opacity: 0; }}
                to {{ opacity: 1; }}
            }}

            .fade-in {{
                animation: fadeIn 0.5s ease;
            }}

            /* Адаптивность */
            @media (max-width: 768px) {{
                .stats-grid {{
                    grid-template-columns: 1fr;
                }}

                .images-grid {{
                    grid-template-columns: 1fr;
                }}

                .header h1 {{
                    font-size: 22px;
                }}

                .stat-value {{
                    font-size: 28px;
                }}

                .objects-table {{
                    font-size: 10px;
                }}
            }}

            @media (max-width: 480px) {{
                body {{
                    padding: 10px;
                }}

                .header, .class-distribution, .images-section, .stat-card {{
                    padding: 20px;
                }}

                .image-container {{
                    height: 200px;
                }}

                .image-name {{
                    font-size: 14px;
                }}

                .objects-count {{
                    font-size: 10px;
                    padding: 6px 10px;
                }}
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <!-- Заголовок -->
            <div class="header">
                <h1>Отчет по сегментации деталей вагонов</h1>
                <p>Результаты сегментации объектов с использованием YOLO модели</p>
                <div class="header-meta">
                    <div>📅 {datetime.now().strftime('%d.%m.%Y %H:%M')}</div>
                    <div>📁 Источник: {source_path}</div>
                    <div>🤖 Модель: YOLOv11 Segment</div>
                </div>
            </div>

            <!-- Статистика объектов -->
            <div class="stats-grid">
                <div class="stat-card fade-in">
                    <div class="stat-icon">🖼️</div>
                    <div class="stat-value">{total_images}</div>
                    <div class="stat-label">Обработано изображений</div>
                </div>

                <div class="stat-card fade-in">
                    <div class="stat-icon">🎯</div>
                    <div class="stat-value">{total_objects}</div>
                    <div class="stat-label">Обнаружено объектов</div>
                </div>

                <div class="stat-card fade-in">
                    <div class="stat-icon">🏷️</div>
                    <div class="stat-value">{len(class_counts)}</div>
                    <div class="stat-label">Классов обнаружено</div>
                </div>

                <div class="stat-card fade-in">
                    <div class="stat-icon">📈</div>
                    <div class="stat-value">{avg_confidence:.1%}</div>
                    <div class="stat-label">Средняя уверенность</div>
                </div>
            </div>

            <!-- Статистика масок -->
            {mask_stats_html}

            <!-- Распределение по классам -->
            <div class="class-distribution fade-in">
                <h2 class="distribution-header">Распределение по классам</h2>
                {class_distribution_html if class_distribution_html else
    '<div class="empty-state">Классы не обнаружены</div>'}
            </div>

            <!-- Результаты по изображениям -->
            <div class="images-section fade-in">
                <h2 class="section-title">Результаты сегментации</h2>
                {"<p style='color: #7f8c8d; margin-bottom: 20px;'>Показано " + str(len(image_reports)) + " изображений</p>"
    if image_reports else ''}

                <div class="images-grid">
                    {images_html if images_html else
    '<div class="empty-state"><h3>Объекты не обнаружены</h3><p>Попробуйте уменьшить порог уверенности или проверить качество изображений</p></div>'}
                </div>
            </div>

            <!-- Подвал -->
            <div class="footer">
                <p>Отчет сгенерирован автоматически • Сегментация выполнена с использованием Ultralytics YOLO Segment</p>
                <p style="margin-top: 10px; font-size: 12px; opacity: 0.8;">
                    📊 Координаты указаны в формате: x1, y1 (левый верхний), x2, y2 (правый нижний) пиксели<br>
                    🔲 Маски содержат полигоны для точного выделения объектов
                </p>
            </div>
        </div>

        <!-- Модальное окно для полного экрана -->
        <div id="fullscreenModal" class="fullscreen-modal">
            <button class="modal-close" onclick="closeFullscreenImage()">✕</button>
            <img id="fullscreenImg" class="fullscreen-image" alt="Увеличенное изображение">
            <div id="imageTitle" class="image-title"></div>
        </div>

        <script>
            // Функция для открытия изображения на весь экран
            function openFullscreenImage(src, title) {{
                console.log('Открытие изображения:', src, title);
                const modal = document.getElementById('fullscreenModal');
                const img = document.getElementById('fullscreenImg');
                const titleEl = document.getElementById('imageTitle');

                // Устанавливаем источник и заголовок
                img.src = src;
                titleEl.textContent = title || 'Изображение';

                // Показываем модальное окно
                modal.classList.add('active');

                // Блокируем прокрутку страницы
                document.body.style.overflow = 'hidden';
            }}

            // Функция для закрытия модального окна
            function closeFullscreenImage() {{
                const modal = document.getElementById('fullscreenModal');
                modal.classList.remove('active');

                // Разблокируем прокрутку страницы
                document.body.style.overflow = 'auto';
            }}

            // Закрытие по клику на фон
            document.getElementById('fullscreenModal').addEventListener('click', function(e) {{
                if (e.target === this) {{
                    closeFullscreenImage();
                }}
            }});

            // Закрытие по клавише Escape
            document.addEventListener('keydown', function(e) {{
                if (e.key === 'Escape') {{
                    closeFullscreenImage();
                }}
            }});

            // Функция для показа/скрытия всех объектов
            function toggleAllObjects(imageId) {{
                const hiddenObjects = document.getElementById(imageId + '_hidden');
                const button = document.querySelector('#' + imageId + ' .show-all-btn');

                if (!hiddenObjects || !button) return;

                if (hiddenObjects.style.display === 'none') {{
                    hiddenObjects.style.display = 'table-row-group';
                    button.textContent = 'Скрыть детали';
                }} else {{
                    hiddenObjects.style.display = 'none';
                    const hiddenRows = hiddenObjects.querySelectorAll('tr').length;
                    button.textContent = 'Показать все (' + hiddenRows + ' скрыто)';
                }}
            }}

            // Плавная загрузка изображений
            document.addEventListener('DOMContentLoaded', function() {{
                const images = document.querySelectorAll('.detected-image');

                images.forEach(img => {{
                    img.onload = function() {{
                        this.style.opacity = '1';
                    }};
                    img.style.opacity = '0';
                    img.style.transition = 'opacity 0.5s ease';

                    // Принудительная загрузка
                    if (img.complete) {{
                        img.style.opacity = '1';
                    }}
                }});

                // Анимация полосок уверенности
                const confidenceBars = document.querySelectorAll('.confidence-fill');
                confidenceBars.forEach(bar => {{
                    const width = bar.style.width;
                    bar.style.width = '0';
                    setTimeout(() => {{
                        bar.style.width = width;
                    }}, 100);
                }});

                // Подсветка строк таблицы
                const tableRows = document.querySelectorAll('.objects-table tbody tr');
                tableRows.forEach(row => {{
                    row.addEventListener('mouseenter', function() {{
                        this.style.backgroundColor = '#f8f9fa';
                    }});
                    row.addEventListener('mouseleave', function() {{
                        this.style.backgroundColor = '';
                    }});
                }});

                // Для отладки: логируем все изображения
                console.log('Загружено изображений:', images.length);
            }});

            // Альтернативный способ: добавляем обработчик клика на весь контейнер изображения
            document.addEventListener('click', function(e) {{
                // Проверяем, был ли клик по оверлею или иконке лупы
                if (e.target.closest('.image-overlay') || e.target.classList.contains('zoom-icon')) {{
                    const overlay = e.target.closest('.image-overlay');
                    if (overlay && overlay.onclick) {{
                        // Выполняем onclick обработчик оверлея
                        overlay.onclick();
                    }}
                }}
            }});
        </script>
    </body>
    </html>'''


def main():
    """Основная функция"""

    # Проверяем существование модели
    model_path = 'wagon_fixed/exp2/weights/best.pt'
    if not os.path.exists(model_path):
        print(f"❌ Модель не найдена: {model_path}")
        print("Сначала обучите модель или укажите правильный путь")
        return

    print("🚀 Загружаю модель сегментации...")
    try:
        # Явно указываем device для избежания проблем с CUDA
        import torch
        if torch.cuda.is_available():
            print(f"✅ CUDA доступна: {torch.cuda.get_device_name(0)}")
            device = 'cuda'
        else:
            print("⚠️ CUDA не доступна, использую CPU")
            device = 'cpu'

        model = YOLO(model_path)
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return

    # Указываем источник
    source_path = 'images/val'
    if not os.path.exists(source_path):
        print(f"❌ Папка не найдена: {source_path}")
        print("Создайте папку images/val или укажите другой путь")
        return

    print(f"📂 Обрабатываю: {source_path}")
    print("⏳ Пожалуйста, подождите...")

    try:
        # Сначала попробуем использовать CPU для избежания проблем с памятью
        results = model.predict(
            source=source_path,
            save=True,  # Сохранять изображения с результатами
            save_txt=False,  # Сохранять текстовые файлы с результатами
            save_conf=True,  # Сохранять confidence scores
            conf=0.25,  # Порог confidence
            iou=0.45,  # Порог IoU для NMS
            imgsz=640,  # Размер изображения
            line_width=2,  # Толщина линий
            show_labels=True,  # Показывать метки
            show_conf=True,  # Показывать confidence
            verbose=False,  # Не выводить подробную информацию
            show_boxes=True,  # Показывать bounding boxes (исправляем deprecated warning)
            retina_masks=True,  # Высококачественные маски
            device='cpu',  # Используем CPU для избежания проблем с памятью
            max_det=50,  # Ограничиваем количество детекций
            stream=False,  # Не использовать потоковую обработку
        )

        print(f"✅ Обработано {len(results)} изображений")

        # Проверяем наличие масок
        masks_found = sum(1 for r in results if hasattr(r, 'masks') and r.masks is not None)
        print(f"🔲 Масок найдено: {masks_found}")

        # Генерируем отчет
        print("📊 Создаю HTML отчет...")
        report_file = generate_html_report(results, source_path, output_dir='segmentation_report')

        # Дополнительная информация
        total_objects = sum(len(r.boxes) if hasattr(r, 'boxes') and r.boxes is not None else 0 for r in results)
        total_masks = sum(len(r.masks) if hasattr(r, 'masks') and r.masks is not None else 0 for r in results)
        images_with_objects = sum(
            1 for r in results if hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0)

        print("\n" + "=" * 50)
        print("📈 СТАТИСТИКА СЕГМЕНТАЦИИ:")
        print("=" * 50)
        print(f"   📁 Изображений обработано: {len(results)}")
        print(f"   🎯 Объектов обнаружено: {total_objects}")
        print(f"   🔲 Масок создано: {total_masks}")
        print(
            f"   🖼️ Изображений с объектами: {images_with_objects}/{len(results)} ({images_with_objects / len(results) * 100:.1f}%)")
        print(f"   📊 Среднее объектов на изображение: {total_objects / len(results):.2f}" if len(results) > 0 else "0")

        if total_objects > 0:
            all_confidences = []
            for r in results:
                if hasattr(r, 'boxes') and r.boxes is not None and len(r.boxes) > 0:
                    all_confidences.extend(r.boxes.conf.cpu().numpy())
            print(
                f"   📈 Средняя уверенность: {sum(all_confidences) / len(all_confidences):.1%}" if all_confidences else "0%")

        print("=" * 50)
        print(f"\n✨ Отчет сохранен: {os.path.abspath(report_file)}")
        print(f"📂 Папка с отчетом: {os.path.abspath('segmentation_report')}")

        # Информация о сохраненных файлах
        if os.path.exists('runs/segment/predict'):
            print(f"📁 Результаты сохранены в: runs/segment/predict/")
            # Проверяем что сохранилось
            for root, dirs, files in os.walk('runs/segment/predict'):
                if files:
                    print(f"   📄 Файлов в {root}: {len(files)}")
                    for file in files[:5]:  # Показываем первые 5 файлов
                        print(f"     • {file}")

        # Автоматическое открытие в браузере
        try:
            import webbrowser
            webbrowser.open(f'file://{os.path.abspath(report_file)}')
            print("🌐 Открываю отчет в браузере...")
        except:
            print("📋 Отчет готов. Откройте файл в браузере вручную.")

        # Дополнительные файлы
        print("\n💡 Дополнительные файлы:")
        print(f"   • 📸 Изображения с масками: segmentation_report/images/")
        print(f"   • 📊 HTML отчет: segmentation_report/segmentation_report.html")

    except Exception as e:
        print(f"❌ Ошибка при обработке: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()