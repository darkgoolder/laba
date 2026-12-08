# Паспорт эксперимента — ЛР12, вариант 21

- Дата:            2026-12-07T22:53:07.176
- Среда:           Engee, Python 3.11, PyTorch 2.4.1 (см. вывод шага 2)
- Набор:           disc_rect (жёлтый диск + зелёный прямоугольник, 32×32;
                   4096 обучающих, 1024 тестовых)
- Режим A:         lr_g=2e-4, lr_d=1e-3, beta1=0.5, n_critic=5,
                   steps=1000, batch=64, sn=False, loss=nonsat
- Режим B:         A + sn=True
- Приём:           спектральная нормализация D (Miyato и др., arXiv:1802.05957)
- Seed:            101, 102, 103, 104, 105
- Потоки:          4 (LAB_THREADS по умолчанию)
- Обучений:        10 (5 seed × 2 режима)
- Время прогона:   см. поле seconds в summary21.csv
- Артефакты:       samples/*.pt, reports/*.json, reports/*.txt, reports/*.csv
