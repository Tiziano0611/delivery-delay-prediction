"""Costruzione del dataset per il modello: una riga per ordine.

REGOLA D'ORO DEL PROGETTO: ogni variabile deve essere nota nel momento in cui
il modello viene usato, cioè quando l'ordine viene approvato e prima che parta.
Niente date di consegna, niente recensioni, niente informazioni "dal futuro"
(questo errore si chiama *data leakage* e rende un modello inutile in produzione).
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

START, END = "2017-01-01", "2018-09-01"


# ---------------------------------------------------------------------------
# Caricamento
# ---------------------------------------------------------------------------
def load_raw(raw_dir=RAW):
    zip_as_text = {"customer_zip_code_prefix": str, "seller_zip_code_prefix": str,
                   "geolocation_zip_code_prefix": str}
    read = lambda name: pd.read_csv(raw_dir / f"{name}.csv", dtype=zip_as_text, low_memory=False)

    orders = read("olist_orders_dataset")
    for c in ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
              "order_delivered_customer_date", "order_estimated_delivery_date"]:
        orders[c] = pd.to_datetime(orders[c])

    tables = {
        "orders": orders,
        "items": read("olist_order_items_dataset"),
        "customers": read("olist_customers_dataset"),
        "sellers": read("olist_sellers_dataset"),
        "products": read("olist_products_dataset"),
        "translation": read("product_category_name_translation"),
        "geo": read("olist_geolocation_dataset"),
    }
    # I CAP hanno 5 cifre ma in alcuni file gli zeri iniziali sono stati persi
    # ("1037" invece di "01037"): li uniformo, altrimenti i join falliscono
    for name, col in [("customers", "customer_zip_code_prefix"), ("sellers", "seller_zip_code_prefix"),
                      ("geo", "geolocation_zip_code_prefix")]:
        tables[name][col] = tables[name][col].str.zfill(5)
    return tables


# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
def add_target(orders):
    """late = 1 se l'ordine arriva DOPO la data promessa al cliente (confronto tra date)."""
    o = orders.copy()
    delivered_day = o["order_delivered_customer_date"].dt.normalize()
    promised_day = o["order_estimated_delivery_date"].dt.normalize()
    o["late"] = (delivered_day > promised_day).astype(int)
    # Per ordini non (ancora) consegnati il ritardo non è osservabile: NaN
    o.loc[o["order_delivered_customer_date"].isna(), "late"] = np.nan
    return o


# ---------------------------------------------------------------------------
# Distanza venditore -> cliente
# ---------------------------------------------------------------------------
def zip_coordinates(geo):
    """Coordinate mediane per prefisso di CAP (il dataset ha più punti per CAP)."""
    g = geo[geo["geolocation_lat"].between(-34, 6) & geo["geolocation_lng"].between(-74, -34)]
    return g.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median()


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------------------
# Variabili "di rete": stato del sistema logistico nei giorni precedenti
# ---------------------------------------------------------------------------
def network_features(orders):
    """Per ogni giorno d calcola, usando SOLO informazioni note al giorno d:

    - network_late_rate_14d: % di ordini in ritardo tra quelli con data promessa
      nei 14 giorni precedenti. Se la data promessa è passata, sappiamo già se
      l'ordine è arrivato in tempo oppure no: nessuna informazione dal futuro.
    - volume_ratio_7d: ordini degli ultimi 7 giorni rispetto alla media delle
      4 settimane precedenti (>1 = rete più carica del solito).
    """
    o = orders[orders["order_status"] != "canceled"].copy()
    promised_day = o["order_estimated_delivery_date"].dt.normalize()
    delivered_day = o["order_delivered_customer_date"].dt.normalize()
    # in ritardo = non consegnato entro la data promessa (anche se non ancora consegnato)
    o["late_known"] = ~(delivered_day <= promised_day)
    o["promised_day"] = promised_day

    days = pd.date_range("2016-09-01", "2018-11-30", freq="D")
    by_promise = o.groupby("promised_day")["late_known"].agg(["sum", "count"]).reindex(days, fill_value=0)
    # finestra [d-14, d-1]: shift(1) esclude il giorno stesso
    late_14 = by_promise["sum"].rolling(14, min_periods=1).sum().shift(1)
    cnt_14 = by_promise["count"].rolling(14, min_periods=1).sum().shift(1)

    purchases = o.groupby(o["order_purchase_timestamp"].dt.normalize()).size().reindex(days, fill_value=0)
    last_7 = purchases.rolling(7).sum().shift(1)
    prev_28 = purchases.rolling(28).sum().shift(8) / 4

    return pd.DataFrame({
        "network_late_rate_14d": late_14 / cnt_14.replace(0, np.nan),
        "volume_ratio_7d": last_7 / prev_28.replace(0, np.nan),
    }, index=days)


# ---------------------------------------------------------------------------
# Storico del venditore (calcolato senza guardare al futuro)
# ---------------------------------------------------------------------------
def seller_history(orders_main_seller, prior, strength=10):
    """Tasso di ritardo del venditore sugli ordini con data promessa PRIMA dell'acquisto.

    Usa merge_asof: per ogni ordine prende la situazione del venditore al giorno
    precedente l'acquisto. Il tasso è "smussato" verso la media generale
    (prior) quando il venditore ha pochi ordini alle spalle.
    """
    o = orders_main_seller.dropna(subset=["late"]).copy()
    o["promised_day"] = o["order_estimated_delivery_date"].dt.normalize()
    daily = (o.groupby(["seller_id", "promised_day"])["late"].agg(["sum", "count"])
             .groupby(level=0).cumsum().reset_index()
             .rename(columns={"sum": "cum_late", "count": "cum_orders"}))

    query = orders_main_seller[["order_id", "seller_id", "order_purchase_timestamp"]].copy()
    query["purchase_day"] = query["order_purchase_timestamp"].dt.normalize()
    query = query.sort_values("purchase_day")
    daily = daily.sort_values("promised_day")

    merged = pd.merge_asof(query, daily, left_on="purchase_day", right_on="promised_day",
                           by="seller_id", allow_exact_matches=False)
    merged[["cum_late", "cum_orders"]] = merged[["cum_late", "cum_orders"]].fillna(0)
    merged["seller_late_rate_hist"] = (merged["cum_late"] + prior * strength) / (merged["cum_orders"] + strength)
    merged["seller_past_orders"] = merged["cum_orders"]
    return merged[["order_id", "seller_late_rate_hist", "seller_past_orders"]]


# ---------------------------------------------------------------------------
# Tempo tipico della tratta (stato venditore -> stato cliente)
# ---------------------------------------------------------------------------
def route_history(df, prior_days, strength=20):
    """Giorni medi di consegna sulla tratta, usando solo ordini GIÀ consegnati
    prima del giorno di acquisto. Da qui nasce slack_days:

        slack_days = giorni promessi al cliente - giorni tipici della tratta

    Uno slack piccolo (o negativo) significa una promessa "stretta": è
    l'intuizione di chiunque abbia lavorato in un corriere.
    """
    o = df.dropna(subset=["order_delivered_customer_date"]).copy()
    o["route"] = o["seller_state"] + ">" + o["customer_state"]
    o["delivered_day"] = o["order_delivered_customer_date"].dt.normalize()
    o["days"] = (o["order_delivered_customer_date"] - o["order_purchase_timestamp"]).dt.total_seconds() / 86400
    events = (o.groupby(["route", "delivered_day"])["days"].agg(["sum", "count"])
              .groupby(level=0).cumsum().reset_index().sort_values("delivered_day"))

    query = df[["order_id", "seller_state", "customer_state", "order_purchase_timestamp"]].copy()
    query["route"] = query["seller_state"] + ">" + query["customer_state"]
    query["purchase_day"] = query["order_purchase_timestamp"].dt.normalize()
    query = query.sort_values("purchase_day")

    m = pd.merge_asof(query, events, left_on="purchase_day", right_on="delivered_day",
                      by="route", allow_exact_matches=False)
    m[["sum", "count"]] = m[["sum", "count"]].fillna(0)
    m["route_days_hist"] = (m["sum"] + prior_days * strength) / (m["count"] + strength)
    return m[["order_id", "route_days_hist"]]


# ---------------------------------------------------------------------------
# Dataset finale
# ---------------------------------------------------------------------------
def build_dataset(raw_dir=RAW):
    d = load_raw(raw_dir)
    orders = add_target(d["orders"])

    # --- righe d'ordine arricchite con prodotto e venditore
    products = d["products"].merge(d["translation"], on="product_category_name", how="left")
    products["category"] = products["product_category_name_english"].fillna("unknown")
    products["volume_l"] = (products["product_length_cm"] * products["product_height_cm"]
                            * products["product_width_cm"]) / 1000
    items = (d["items"]
             .merge(products[["product_id", "category", "product_weight_g", "volume_l"]], on="product_id", how="left")
             .merge(d["sellers"], on="seller_id", how="left"))

    # --- venditore principale = quello con il valore più alto nell'ordine
    main = (items.sort_values("price", ascending=False)
            .drop_duplicates("order_id")[["order_id", "seller_id", "seller_zip_code_prefix",
                                          "seller_state", "category"]])

    agg = items.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_sellers=("seller_id", "nunique"),
        n_products=("product_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        total_weight_kg=("product_weight_g", lambda s: s.sum() / 1000),
        total_volume_l=("volume_l", "sum"),
    ).reset_index()

    df = (orders.merge(d["customers"], on="customer_id", how="left")
          .merge(main, on="order_id", how="inner")
          .merge(agg, on="order_id", how="left"))

    # --- distanza
    coords = zip_coordinates(d["geo"])
    cust = coords.reindex(df["customer_zip_code_prefix"]).to_numpy()
    sell = coords.reindex(df["seller_zip_code_prefix"]).to_numpy()
    df["distance_km"] = haversine_km(cust[:, 0], cust[:, 1], sell[:, 0], sell[:, 1])
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)

    # --- tempi
    p = df["order_purchase_timestamp"]
    df["promised_days"] = (df["order_estimated_delivery_date"].dt.normalize() - p.dt.normalize()).dt.days
    df["approval_hours"] = (df["order_approved_at"] - p).dt.total_seconds() / 3600
    df["purchase_dow"] = p.dt.dayofweek
    df["purchase_hour"] = p.dt.hour
    df["purchase_month"] = p.dt.month
    df["freight_ratio"] = df["total_freight"] / df["total_price"]

    # --- rete e storico venditore
    df["purchase_day"] = p.dt.normalize()
    df = df.merge(network_features(orders), left_on="purchase_day", right_index=True, how="left")
    # valore di partenza per i venditori senza storico: tasso medio del 2017
    # (solo periodo di training, per non usare informazioni del test)
    prior = orders.loc[orders["order_purchase_timestamp"] < "2018-01-01", "late"].mean()
    df = df.merge(seller_history(df, prior=prior), on="order_id", how="left")
    train_period = df["order_purchase_timestamp"] < "2018-01-01"
    prior_days = ((df.loc[train_period, "order_delivered_customer_date"]
                   - df.loc[train_period, "order_purchase_timestamp"]).dt.total_seconds() / 86400).mean()
    df = df.merge(route_history(df, prior_days=prior_days), on="order_id", how="left")
    df["slack_days"] = df["promised_days"] - df["route_days_hist"]

    # --- perimetro: ordini consegnati (target osservabile), periodo completo
    p = df["order_purchase_timestamp"]
    df = df[(p >= START) & (p < END) & (df["order_status"] == "delivered") & df["late"].notna()]
    df["late"] = df["late"].astype(int)
    return df.reset_index(drop=True)


NUMERIC_FEATURES = [
    "promised_days", "distance_km", "same_state", "approval_hours",
    "n_items", "n_sellers", "n_products", "total_price", "total_freight", "freight_ratio",
    "total_weight_kg", "total_volume_l", "purchase_dow", "purchase_hour", "purchase_month",
    "network_late_rate_14d", "volume_ratio_7d", "seller_late_rate_hist", "seller_past_orders",
    "route_days_hist", "slack_days",
]
CATEGORICAL_FEATURES = ["customer_state", "seller_state", "category"]
TARGET = "late"
