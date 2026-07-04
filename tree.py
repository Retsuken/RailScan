import os
import argparse
from pathlib import Path


def generate_windows_structure(start_path, output_file, exclude_dirs=None, exclude_extensions=None):
    """
    Генерирует структуру проекта в формате Windows путей
    """
    if exclude_dirs is None:
        exclude_dirs = {'.git', '__pycache__', '.pytest_cache', '.ruff_cache', '.mypy_cache'}

    if exclude_extensions is None:
        exclude_extensions = {'.pyc', '.pyo', '.pyd', '.so', '.dll', '.exe'}

    start_path = Path(start_path).resolve()

    with open(output_file, 'w', encoding='utf-8') as f:
        # Записываем корневую директорию
        f.write(f'\\{start_path.name}\n')

        # Рекурсивно обходим все файлы и папки
        for root, dirs, files in os.walk(start_path):
            # Преобразуем путь в Windows формат
            rel_path = Path(root).relative_to(start_path)

            # Пропускаем корневую директорию (уже записали)
            if rel_path == Path('.'):
                current_dir_path = f'\\{start_path.name}'
            else:
                current_dir_path = f'\\{start_path.name}\\{rel_path}'

            # Исключаем ненужные директории
            dirs[:] = [d for d in dirs if d not in exclude_dirs]

            # Записываем текущую директорию
            if rel_path != Path('.'):
                f.write(f'{current_dir_path}\\\n')

            # Записываем файлы в текущей директории
            for file in files:
                file_ext = Path(file).suffix
                if file_ext not in exclude_extensions:
                    file_path = f'{current_dir_path}\\{file}'
                    f.write(f'{file_path}\n')


def main():
    parser = argparse.ArgumentParser(description='Генератор структуры проекта в Windows формате')
    parser.add_argument('path', nargs='?', default='.',
                        help='Путь к проекту (по умолчанию: текущая директория)')
    parser.add_argument('-o', '--output', default='project_structure.txt',
                        help='Имя выходного файла')
    parser.add_argument('--no-exclude', action='store_true',
                        help='Не исключать системные файлы и папки')

    args = parser.parse_args()

    if args.no_exclude:
        exclude_dirs = set()
        exclude_extensions = set()
    else:
        exclude_dirs = {'.git', '__pycache__', '.pytest_cache', '.ruff_cache',
                        '.mypy_cache', '.idea', '.vscode', 'node_modules',
                        '.venv', 'venv', 'dist', 'build', '.coverage', 'htmlcov','.venv1','bd','temp','staticfiles','fontawesome',}
        exclude_extensions = {'.pyc', '.pyo', '.pyd', '.so', '.dll', '.exe',
                              '.cache', '.tmp', '.log'}

    print("Генерация структуры проекта...")
    print(f"Путь: {os.path.abspath(args.path)}")
    print(f"Выходной файл: {args.output}")

    try:
        generate_windows_structure(
            start_path=args.path,
            output_file=args.output,
            exclude_dirs=exclude_dirs,
            exclude_extensions=exclude_extensions
        )

        # Показываем статистику
        with open(args.output, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        print(f"\nСтруктура проекта сохранена в файл: {args.output}")
        print(f"Количество элементов: {len(lines)}")

        # Показываем превью
        print("\nПревью структуры:")
        for i, line in enumerate(lines[:30]):
            print(line.rstrip())
        if len(lines) > 30:
            print("... (файл продолжается)")

    except Exception as e:
        print(f"Ошибка: {e}")


if __name__ == "__main__":
    main()