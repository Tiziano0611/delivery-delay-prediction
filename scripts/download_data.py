"""Scarica il dataset pubblico Olist (Brazilian E-Commerce) in data/raw/.

Fonte originale: Kaggle, "Brazilian E-Commerce Public Dataset by Olist"
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce  (licenza CC BY-NC-SA 4.0)

Per comodità lo script scarica una copia identica pubblicata su GitHub,
così non serve un account Kaggle. In alternativa: scarica lo zip da Kaggle
ed estrai i CSV in data/raw/.

Uso:  python scripts/download_data.py
"""
import shutil
import ssl
from pathlib import Path
from urllib.request import urlopen


def urlretrieve(url, target):
    """Scarica un file in `target`.

    Usa i certificati del pacchetto certifi, se installato: evita l'errore
    CERTIFICATE_VERIFY_FAILED che capita con il Python di python.org su Mac.
    Scrive prima su un file .part, così un download interrotto non lascia
    un file a metà che lo script considererebbe "già presente".
    """
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = None
    target = Path(target)
    partial = target.with_name(target.name + ".part")
    with urlopen(url, context=context) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)
    partial.rename(target)


BASE_URL = "https://raw.githubusercontent.com/Athospd/work-at-olist-data/master/datasets/"
FILES = [
    "olist_customers_dataset.csv",
    "olist_geolocation_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_products_dataset.csv",
    "olist_sellers_dataset.csv",
    "product_category_name_translation.csv",
]

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = RAW_DIR / name
        if target.exists():
            print(f"già presente: {name}")
            continue
        print(f"scarico {name} ...")
        urlretrieve(BASE_URL + name, target)
    print(f"Fatto. File in {RAW_DIR}")


if __name__ == "__main__":
    main()
