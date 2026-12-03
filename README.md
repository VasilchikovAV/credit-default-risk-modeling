# Credit Default Risk

Модель оценивает риск дефолта держателя кредитной карты в следующем месяце по кредитному лимиту, выпискам и истории платежей. В исследовании используется набор UCI Default of Credit Card Clients. В нем 30 000 клиентов и 23 исходных признака.

## Результат

На отложенной выборке из **4 504 наблюдений** получены следующие метрики.

| ROC-AUC | Average Precision | Brier score |
| ---: | ---: | ---: |
| **0,780** | 0,569 | 0,133 |

95%-й доверительный интервал ROC-AUC по 200 групповым bootstrap-повторам составил от 0,763 до 0,794. [Отчет контрольного запуска](reports/verification.md)

![ROC-кривая, PR-кривая и матрица ошибок на отложенной выборке](artifacts/test_quality.png)

## Как выбрана модель

1. Записи с одинаковыми исходными признаками объединены в группы. Каждая группа целиком попадает в одну из четырех выборок (train, validation, calibration или test).
2. Из истории платежей рассчитаны семь дополнительных признаков. Среди них максимальная задержка, число просрочек и отношения сумм к кредитному лимиту. Пайплайн строит эти признаки из исходных полей при обучении и прогнозировании.
3. Сравнивались семь заданных вручную конфигураций логистической регрессии, случайного леса и HistGradientBoosting. HistGradientBoosting на 30 признаках получил ROC-AUC 0,7763 на валидационной выборке. Набор из 27 признаков, отобранных по permutation importance, дал 0,7759. В итоговой модели используется полный набор.
4. Сигмоидальный калибратор обучен на отдельной части данных. Brier score на валидационной выборке вырос с 0,13649 до 0,13671, поэтому сохранены исходные вероятности. Порог 0,24 выбран на валидации для условного сценария доходов и потерь. Итоговые метрики рассчитаны на тестовой выборке.

Результаты относятся к одному историческому набору. Порог отражает допущения сценария, а перенос качества во времени требует отдельной оценки.

## Запуск ноутбука в Windows

Скачайте и распакуйте репозиторий целиком. Откройте PowerShell в папке проекта с `pyproject.toml`. Для команд ниже нужен установленный Python 3.12.

~~~powershell
py -3.12 -m venv .venv
$pythonExe = '.\.venv\Scripts\python.exe'
& $pythonExe -m pip install -r requirements.txt jupyterlab
& $pythonExe -m jupyterlab notebooks/research_revised.ipynb
~~~

В JupyterLab запустите все ячейки. Если локального CSV нет, при первом запуске он скачивается с UCI в `data/raw/default_credit_card.csv`. В Colab для такой же структуры папок используется корень `/content/uci_default_project`.

[Исследовательский ноутбук](notebooks/research_revised.ipynb)

## Быстрый прогноз

Готовая модель находится в `artifacts/model.joblib`. Для прогноза достаточно CSV или JSON с 23 исходными полями. Команды PowerShell выполняются из папки проекта. Проверено на Python 3.12.14.

~~~powershell
py -3.12 -m venv .venv
$pythonExe = '.\.venv\Scripts\python.exe'
& $pythonExe -m pip install -r requirements.txt

$runDir = Join-Path ([System.IO.Path]::GetTempPath()) 'credit-default-risk-uci'
& $pythonExe -m credit_risk.predict --input examples/input.json --output (Join-Path $runDir 'predictions.json')
Get-Content -LiteralPath (Join-Path $runDir 'predictions.json')
~~~

В результате есть поля `probability_default` и `predicted_default`. Для первой записи из примера вероятность около 0,79545, класс равен 1. При готовом окружении укажите путь к его интерпретатору в `$pythonExe`. [Формат входа](data/README.md) · [Пример результата](artifacts/example_predictions.json)

## Повторное обучение

Продолжите в том же окне PowerShell. Команда использует локальный `data/raw/default_credit_card.csv` или скачивает его при первом запуске. Результаты записываются в папку запуска, заданную в `--out`.

~~~powershell
& $pythonExe -m credit_risk.train --download --out (Join-Path $runDir 'retrain\artifacts')
& $pythonExe -m unittest discover -s tests -v
~~~

`train` воспроизводит обучение выбранной конфигурации с исходным разбиением и порогом 0,24. В ноутбуке показаны сравнение моделей, отбор признаков и проверка калибровки. Ноутбук, CLI и готовая модель проверены со scikit-learn 1.8.0. [Сверка результатов](reports/verification.md)

Набор данных опубликован UCI. DOI 10.24432/C55S3H. [Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
