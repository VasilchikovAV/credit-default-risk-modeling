# Данные

Источник: UCI Default of Credit Card Clients, DOI 10.24432/C55S3H.
Скачать CSV можно командой python -m credit_risk.train --download.
Исходные данные в Git не включаются; локально хранятся в data/raw.

Данные: 30 000 строк. Разбиение по одинаковым входным векторам примерно 60/15/10/15; фактические размеры записаны в metadata.json. Наборы одних и тех же входных векторов не пересекаются между частями.

Для прогноза требуются:
LIMIT_BAL, SEX, EDUCATION, MARRIAGE, AGE, PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6,
BILL_AMT1…BILL_AMT6, PAY_AMT1…PAY_AMT6.
Поддерживаются также исходные имена UCI X1…X23. ID и DEFAULT для прогноза не требуются.

Пример: examples/input.json. Возвращаются probability_default и predicted_default.

