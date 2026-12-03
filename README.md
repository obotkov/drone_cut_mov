# Cut Movie — разбор видео с дрона DJI

Веб-инструмент для просмотра, отбраковки и нарезки видео с DJI для фотостоков.
Сервер — Fedora с RTX 5080 (вся тяжёлая работа), клиент — Mac через браузер.

```
 Mac (Safari/Chrome) ──http:8000──▶ Fedora: Docker-контейнер drone-review
                                     ├─ FastAPI + веб-интерфейс
                                     ├─ анализ: OpenCV (оптический поток) + SRT
                                     ├─ экспорт: ffmpeg  NVDEC → фильтры → NVENC
                                     └─ кэш анализа (локальный SSD)
                                              │ NFS / SMB (только чтение)
                         NAS  /  общая папка на Mac  ── DJI_*.MP4 / .LRF / .SRT
```

## Что умеет (MVP)

1. **Браузер папок** с превью, статусом проверки и сводкой брака по каждому клипу.
2. **Просмотр с профилем (LUT)**: картинка рендерится через WebGL прямо в браузере, LUT
   включается/выключается мгновенно (клавиша `L`), режим «до/после» пополам (`C`).
   По умолчанию играет LRF-прокси (лёгкий, быстрый по сети), можно переключить на оригинал.
   Для клипов в D-Log/D-Log M «сочный» LUT включается сам.
3. **Поиск брака** по каждой полсекунде клипа:
   * тряска (высокочастотное дрожание кадра),
   * резкие повороты: панорама/рысканье, рывки, крен горизонта, поворот траектории по GPS,
     скорость подвеса (если модель пишет её в SRT),
   * засвет (выбитые света), скачки экспозиции (по кадру и по ISO/выдержке из SRT),
   * мыло и провалы в тенях.
4. **Автонарезка для стоков**: из «чистых» участков собираются сегменты 5–20 с
   (настраивается), с отступом от брака, у каждого оценка 0–100. Сегменты можно
   включать/выключать, двигать границы, добавлять вручную, гонять по кругу.
5. **Экспорт** выбранных сегментов: H.264 MP4 или HEVC 10-bit на NVENC, либо ProRes 422 HQ;
   по желанию с LUT и стабилизацией (vid.stab, 2 прохода). Звук, субтитры и метаданные
   (GPS, серийник) вырезаются — то, что нужно стокам.
6. **Пересчёт с другими порогами** без повторного анализа — мгновенно.

## Как работает анализ

* Берётся `.LRF` (если есть), декодируется в 320 px ч/б с частотой 10 к/с — минута 4K
  анализируется за секунды. Если LRF нет — MP4 через NVDEC.
* Между кадрами ищется глобальное движение (Lucas–Kanade по 200 точкам + аффинная модель
  с RANSAC; на небе/воде без текстуры — фазовая корреляция).
* Из накопленной траектории камеры: **тряска** = RMS отклонения от сглаженной (окно 1 с)
  траектории в % ширины кадра; **поворот** = сглаженная горизонтальная скорость панорамы
  и её ускорение; **крен** = скорость вращения кадра. Вертикальный поток (полёт вперёд с
  камерой вниз) не штрафуется — это нормальный пролёт.
* `.SRT` даёт GPS (скорость, курс → поворот траектории), ISO/выдержку/EV (скачки
  экспозиции), `color_md` (лог или нет), у некоторых моделей углы подвеса.
* Пороги по умолчанию — в `app/analysis.py` (`Thresholds`), их можно менять в интерфейсе.

> Засвет и тряску в исходнике «вылечить» полностью нельзя: выбитые света не восстановить,
> поэтому такие места просто вырезаются. Лёгкое дрожание убирает стабилизация при экспорте
> (кадр слегка кропается). Сильно трясущиеся куски лучше отбраковывать.

## Установка на Fedora

### 1. Драйвер NVIDIA и Container Toolkit

RTX 50xx требует драйвер 570+ (open-модули ядра). Проще всего через RPM Fusion:
https://rpmfusion.org/Howto/NVIDIA

```bash
# проверка драйвера
nvidia-smi

# Docker CE (https://docs.docker.com/engine/install/fedora/) и NVIDIA Container Toolkit
curl -s -L https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo \
  | sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo
sudo dnf install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# GPU виден из контейнера?
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

### 2. Подключение папок с видео

**NAS по NFS** (`/etc/fstab`):
```
nas.local:/volume1/drone  /mnt/nas/drone  nfs  defaults,_netdev,nofail  0 0
```

**Папка на Mac по SMB.** На Mac: Системные настройки → Основные → Общий доступ →
Общий доступ к файлам, добавить папку. На Fedora:
```bash
sudo dnf install -y cifs-utils
sudo mkdir -p /mnt/mac/drone
printf 'username=ИМЯ_НА_MAC\npassword=ПАРОЛЬ\n' | sudo tee /etc/smb-mac >/dev/null
sudo chmod 600 /etc/smb-mac
# /etc/fstab:
//MacBook.local/Drone  /mnt/mac/drone  cifs  credentials=/etc/smb-mac,vers=3.0,ro,uid=1000,gid=1000,_netdev,nofail  0 0
sudo systemctl daemon-reload && sudo mount -a
```

Пути слева в `docker-compose.yml` → `volumes` поправьте под себя. Ненужный корень
(например, Mac) можно удалить и из `volumes`, и из `MEDIA_ROOTS`.

### 3. Запуск

```bash
cd drone-review
docker compose up -d --build
sudo firewall-cmd --add-port=8000/tcp --permanent && sudo firewall-cmd --reload
```

На Mac откройте `http://<имя-или-IP-fedora>:8000`. Бейдж «GPU: NVENC» вверху
означает, что кодирование идёт на видеокарте.

### Podman вместо Docker

```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
podman build -t drone-review .
podman run -d --name drone-review -p 8000:8000 --device nvidia.com/gpu=all \
  --security-opt label=disable \
  -e MEDIA_ROOTS=/footage/nas -e DATA_DIR=/data -e EXPORT_DIR=/exports \
  -v /mnt/nas/drone:/footage/nas:ro -v /mnt/nas/drone/_stock:/exports \
  -v ./data:/data -v ./luts:/app/luts drone-review
```

### Без контейнера

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python3 run.py                      # видео из ~/Videos
python3 run.py ~/Videos /mnt/nas    # или свои папки
bash packaging/install-desktop.sh   # ярлык с иконкой в меню приложений
```
Нужен ffmpeg с NVENC и libvidstab (на Fedora — `ffmpeg` из RPM Fusion).

`run.py` слушает все сетевые интерфейсы (`0.0.0.0`) и при старте печатает ссылки:

```
 Cut Movie запущен. Открыть в браузере:
   на этой машине:  http://127.0.0.1:8000
   в локальной сети: http://192.168.1.50:8000
```

Та же ссылка показывается в шапке интерфейса — нажатие копирует её. Если с другого
компьютера не открывается, откройте порт в firewalld:
`sudo firewall-cmd --add-port=8000/tcp --permanent && sudo firewall-cmd --reload`.
Флаг `--local` оставляет доступ только с этой машины.

## Выбор папок в интерфейсе

Кнопка «Папки» в шапке: можно добавить или убрать папки с видео и выбрать, куда
сохранять готовые ролики. Выбор запоминается в `data/settings.json`. Папки, явно
переданные в `run.py`, при запуске имеют приоритет над сохранёнными.
В Docker диалог показывает файловую систему контейнера, то есть только то, что
смонтировано в `volumes` (например, `/footage/...`).

## LUT-ы

В `luts/` лежат два встроенных профиля (генерируются `python -m app.luts luts`):
* `dlog_vivid.cube` — плоский D-Log/D-Log M → контрастная сочная картинка (приближение);
* `normal_punchy.cube` — для обычного профиля: чуть больше контраста и насыщенности.

Для точной конвертации скачайте официальный LUT DJI «D-Log M to Rec.709» для своей модели
с сайта DJI и положите `.cube` в `luts/` — он появится в списках без перезапуска.
Подходит и любой свой LUT из DaVinci/Lightroom.

## Экспорт для стоков

Файлы складываются в `EXPORT_DIR/<имя папки>/DJI_..._NN_start-end[_stab][_lut].mp4`.

| Кодек | Когда |
|---|---|
| H.264 MP4 (NVENC, CQ 17) | Универсально: Shutterstock, Adobe Stock, Pond5 принимают |
| HEVC 10-bit MOV (NVENC) | Сохраняет 10 бит лога, если грейдить будете позже |
| ProRes 422 HQ | Максимальное качество, большие файлы (кодируется на CPU) |

Стоки обычно не берут клипы с резкими поворотами, тряской, засветом, логотипами и
оверлеями, а клипы в логе без цветокоррекции продаются хуже — поэтому для «готового
продукта» экспортируйте с LUT.

## API

| Метод | Назначение |
|---|---|
| `GET /api/browse?path=` | папки и клипы со сводкой |
| `GET /api/clip?path=` | метаданные + анализ клипа |
| `POST /api/analyze` `{paths:[], folder, force}` | поставить анализ в очередь |
| `POST /api/resegment` `{paths:[p], thresholds}` | пересчитать сегменты с новыми порогами |
| `POST /api/export` `{path, segments, codec, lut, stabilize}` | экспорт сегментов |
| `GET /api/jobs` | очередь задач |
| `GET /api/media?path=` | отдача видео (поддерживает Range для перемотки) |

## Структура

```
app/srt.py       парсер DJI SRT и телеметрические ряды (скорость, курс, экспозиция)
app/analysis.py  анализ кадров, флаги брака, поиск сегментов, оценка
app/export.py    сборка команд ffmpeg (NVENC/CPU-фолбэк, LUT, vid.stab)
app/luts.py      генерация/список .cube
app/jobs.py      очередь: анализ в 3 потока, экспорт в 1 (GPU)
app/main.py      FastAPI
web/             интерфейс (без сборки, чистый JS + WebGL2)
tests/make_sample.py  синтетический «полёт» с известным браком для проверки
```

## Что дальше (идеи)

* Подстроить пороги на реальном материале (нужен образец MP4+LRF+SRT с вашей модели).
* Горизонт: автоматическое выравнивание завала горизонта при экспорте.
* Оценка «интересности» кадра (не только ровности) и пакетный экспорт лучших N по папке.
* Генерация названий/ключевых слов для стоков по кадрам и GPS.
* Карта полёта по GPS из SRT рядом с плеером.
