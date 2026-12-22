import pandas as pd
from pathlib import Path

data = {
    "date": [
        "2026-01-05", "2026-01-15",
        "2026-02-03", "2026-02-18",
        "2026-03-01", "2026-03-15"
    ],
    "product": [
        "Keyboard", "Mouse", "Keyboard",
        "USB Cable", "Mouse", "USB Cable"
    ],
    "quantity": [2, 3, 1, 4, 2, 5],
    "unit_price": [
        15000, 20000, 15000,
        8000, 20000, 8000
    ]
}

df = pd.DataFrame(data)

Path("data").mkdir(exist_ok=True)

df.to_excel("data/sample_sales.xlsx", index=False)

print("Excel file created successfully!")