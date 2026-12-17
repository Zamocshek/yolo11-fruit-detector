# Детектор яблук і груш на YOLO11 та Flask

Додаткова лабораторна № 8, ПЗ‑14–15. Вебзастосунок приймає фото й позначає знайдені яблука та груші прямокутними рамками.

## Демонстрація

![Flask позначив два яблука та грушу на тестовому фото](evidence/web-mixed.jpg)

[Початковий екран](evidence/web-start.jpg) · [Яблука](evidence/web-apple.jpg) · [Груші](evidence/web-pear.jpg) · [Розмітка даних](evidence/annotations.jpg) · [Графіки навчання](evidence/training-plots.png)

На 12 відкладених фотографіях отримано **mAP@50 0,728** і **mAP@50–95 0,490**. [Тестові метрики за класами](evidence/test-results.json)

## Запуск на Windows

Потрібні Python 3.11 і PowerShell. Клонуйте репозиторій або завантажте його через **Code → Download ZIP**. Виконайте команди з папки проєкту.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Відкрийте [127.0.0.1:5000](http://127.0.0.1:5000). Тестові фото лежать у `dataset/images/test/`. Збережені ваги `weights/best.pt` використовуються під час запуску. Сервер зупиняється після Ctrl+C у терміналі.

## Повторне навчання і тестування

```powershell
.\.venv\Scripts\python.exe train.py --weights yolo11n.pt --epochs 32 --imgsz 448 --batch 8 --device cpu
.\.venv\Scripts\python.exe evaluate.py --weights runs/detect/yolo11n_fruit_detector/weights/best.pt
```

Окремі вибірки містять 52 тренувальні, 12 валідаційних та 12 тестових фото. Під час оцінювання скрипт зберігає метрики на `test` і перевіряє завантаження фото через Flask. Історичні результати записано в `evidence/test-results.json` і `evidence/training-results.csv`.

## Дані й опціональний експорт із Roboflow

Навчальний набір підготовлено локально з фотографій та рамок [Open Images](https://storage.googleapis.com/openimages/web/index.html). Зображення зменшено до 960 пікселів за довшою стороною. Авторство й ліцензії кожного знімка зазначено в `dataset/ATTRIBUTION.csv`. Мітки `0` і `1` відповідають класам `apple` і `pear`.

Для використання версії набору з Roboflow встановіть пакет `roboflow` та передайте в середовищі `ROBOFLOW_API_KEY`, `ROBOFLOW_WORKSPACE`, `ROBOFLOW_PROJECT` і `ROBOFLOW_VERSION`. Команда `python train.py --roboflow` завантажить експорт у форматі YOLOv8 і запустить донавчання. Ключ до проєкту в файлах не зберігається.

Базові ваги належать проєкту [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) й поширюються за умовами [ліцензії Ultralytics](https://www.ultralytics.com/license).
