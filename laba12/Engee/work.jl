# work.jl - ЛР12, вариант 21
# Режим 4 (n_critic=5, lr_d=1e-3), приём - спектральная нормализация D
# Обучение - Python (runner.py), этот файл - оркестратор.
# Запуск: в консоли Engee:  include("work.jl")
using Dates
const VARIANT = 21
const ROOT = @__DIR__
const PY = "/user/.user_venvs/py3.11/bin/python3"
const RUNNER = "runner.py"
cd(ROOT)
mkpath("samples"); mkpath("reports")
function log(msg)
    line = "$(now())  $msg"
    println(line)
    open("journal.md", "a") do f; println(f, line); end
end
function call_runner(step)
    cmd = pipeline(`$PY $RUNNER $step`; stdin=devnull)
    log("вызов: $PY $RUNNER $step")
    run(cmd)
    log("готово: $step")
end

# ШАГ 1. Постановка, гипотеза, допуски
log("Шаг 1: гипотеза и допуски")
open("reports/hypothesis.md", "w") do f
    write(f, """
# ЛР12, вариант $VARIANT

Дата записи: $(now())  (до запуска обучения)

Вариант n = $VARIANT
Режим A: 4 (перекос шагов: n_critic=5, lr_d=1e-3, lr_g=2e-4, beta1=0.5)
Приём:  spectral_norm (sn=True)
Набор:  disc_rect (жёлтый диск + зелёный прямоугольник; 4 фактора)
Seed:   101..105, steps=1000, batch=64, потоки=4

Гипотезы:
Н1 (диагноз). В режиме A D побеждает: D(real)≈0.9, D(fake)≈0.1;
   coverage≈0, diversity << 1 — коллапс мод подтверждён измерением.
Н2 (эффект). Спектральная нормализация ограничивает липшицевость D,
   coverage вырастет > 2s и > допуска 0.10.
Н3 (побочно). nn_psnr изменится ≤0.5 дБ, diversity ≤0.05.

Допуски (зафиксированы до запуска):
   nn_psnr  — 0.5 дБ
   coverage — 0.10
   diversity — 0.05

Ожидание по образцам: проверять, присутствует ли прямоугольник
в нижней части кадра и не сливается ли он с фоном.
""")
end
println(read("reports/hypothesis.md", String))

# ШАГ 2. Проверка среды
log("Шаг 2: проверка среды")
run(`$PY -c "import sys, torch, numpy; print(sys.version); print('torch', torch.__version__); print('numpy', numpy.__version__)"`)

# ШАГ 3. Диагностика режима A (seed 101)
log("Шаг 3: диагностика A (seed 101), снимки 100/300/700/1000")
call_runner("diag")
println("\n--- reports/diag_A$(VARIANT).txt ---")
println(read("reports/diag_A$(VARIANT).txt", String))

# ШАГ 4. Полный прогон варианта: 5 seed × 2 режима
log("Шаг 4: variant_summary($VARIANT) — 10 обучений, ~30–45 мин")
call_runner("variant")
println("\n--- reports/summary$(VARIANT).txt ---")
println(read("reports/summary$(VARIANT).txt", String))

# ШАГ 5. Режим B, seed 101 - "после"
log("Шаг 5: режим B (sn=True), seed 101, снимок шага 1000")
call_runner("ab")
println("\n--- reports/diag_B$(VARIANT).txt ---")
println(read("reports/diag_B$(VARIANT).txt", String))

# ШАГ 6–7. Вердикт по правилу раздела 2.4
log("Шаг 6–7: вердикт по |Δ| > 2s и допуску")
call_runner("verdict")
println("\n--- reports/verdict$(VARIANT).txt ---")
println(read("reports/verdict$(VARIANT).txt", String))

# ШАГ 8. Паспорт эксперимента
log("Шаг 8: паспорт")
open("reports/passport.md", "w") do f
    write(f, """
# Паспорт эксперимента — ЛР12, вариант $VARIANT

- Дата:            $(now())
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
- Время прогона:   см. поле seconds в summary$(VARIANT).csv
- Артефакты:       samples/*.pt, reports/*.json, reports/*.txt, reports/*.csv
""")
end

# ШАГ 9. Напоминание по структуре отчёта
log("Шаг 9: напоминание по отчёту")
println("""
Отчёт (раздел 8, 9 пунктов):
  1. Титул + вариант $VARIANT
  2. Цель, постановка, гипотеза и допуски (датированы до запуска) → reports/hypothesis.md
  3. Режим A: конфигурация + диагностика → reports/diag_A$(VARIANT).txt
  4. Режим B: приём (спектральная нормализация), обоснование
  5. Среда и паспорт → reports/passport.md
  6. Результаты: таблица метрик, листы «до и после», оценки D
     → reports/summary$(VARIANT).txt, reports/summary$(VARIANT).csv, samples/
  7. Анализ: помог / не помог / навредил + причина + угрозы валидности
     → reports/verdict$(VARIANT).txt
  8. Вывод, ограниченный одним режимом
  9. Паспорт + ссылка на архив lr12.zip
""")

# ШАГ 10. Чек-лист и контрольные вопросы
println("""
Чек-лист (критические ошибки — работа не принимается):
  [ ] отказ A подтверждён измерением (D(real), D(fake), coverage, diversity)
  [ ] менялся ровно один приём (sn=True), остальное в A и B совпадает
  [ ] все 5 seed использованы
  [ ] в таблице есть Δ, s, |Δ|/s, признак |Δ| > 2s
  [ ] вывод «помог/не помог/навредил» опирается на 2s И допуск
  [ ] гипотеза записана ДО запуска
  [ ] указано ограничение: проверен только режим 4 / disc_rect
  [ ] на листах «до и после» отмечено: есть ли прямоугольник и не сливается ли
  [ ] паспорт полон: Engee, Python, PyTorch, seed, steps, batch, потоки
  [ ] угрозы валидности перечислены

Контрольные вопросы (раздел 9) — устно на защите.
""")

log("work.jl завершён")