import kagglehub
import pandas as pd
from kagglehub import KaggleDatasetAdapter

DATASET_HANDLE = "yassinbarrigo/moroccan-real-estate"
KAGGLE_CSV_FILE = "avito_maroc_real_estate.csv"


def parse_location(emplacement: str) -> tuple[str, str]:
    """Splits 'Neighborhood, City' into (neighborhood, city)."""
    parts = [p.strip() for p in str(emplacement).split(",") if p.strip()]
    if len(parts) >= 2:
        return parts[0], parts[-1]
    if len(parts) == 1:
        return parts[0], parts[0]
    return "Unknown", "Unknown"


def load_and_process_kaggle_csv(
    dataset_handle: str = DATASET_HANDLE,
    file_path: str = KAGGLE_CSV_FILE,
    sample_size: int = 500,
    random_state: int = 42,
) -> list[dict]:
    """Loads, cleans, aggregates, and formats Kaggle Moroccan real estate data into RAG chunks."""
    df = kagglehub.dataset_load(
        KaggleDatasetAdapter.PANDAS,
        dataset_handle,
        file_path,
    )
    raw_count = len(df)

    # 1. Deduplicate by listing URL
    if "url" in df.columns:
        df = df.drop_duplicates(subset=["url"])

    # 2. Drop rows missing essential fields and coerce numeric columns
    df = df.dropna(subset=["price", "surface_habitable", "emplacement"]).copy()
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["surface_habitable"] = pd.to_numeric(df["surface_habitable"], errors="coerce")
    df = df.dropna(subset=["price", "surface_habitable"])

    # 3. Filter out monthly rentals (< 50,000 MAD) and corrupted area outliers
    df = df[
        (df["price"] >= 50000)
        & (df["surface_habitable"] > 10)
        & (df["surface_habitable"] <= 2000)
    ].copy()

    # 4. Internal data-quality check to drop unrealistic price-to-area typos
    ratio = df["price"] / df["surface_habitable"]
    df = df[(ratio >= 1500) & (ratio <= 60000)].copy()

    # 5. Clean text fields and split neighborhood / city
    df["emplacement_clean"] = df["emplacement"].astype(str).str.strip()
    df["condition_clean"] = df["condition"].fillna("").astype(str).str.strip() if "condition" in df.columns else ""
    df["standing_clean"] = df["standing"].fillna("").astype(str).str.strip() if "standing" in df.columns else ""

    parsed = df["emplacement_clean"].apply(parse_location)
    df["neighborhood"] = [p[0] for p in parsed]
    df["city"] = [p[1] for p in parsed]

    clean_count = len(df)
    chunks: list[dict] = []

    # 6. Build aggregated total property price benchmarks across ALL cleaned rows
    grouped = df.groupby(["city", "neighborhood"])
    for (city, neighborhood), group in grouped:
        if len(group) < 2:
            continue
        avg_price = round(group["price"].mean())
        median_price = round(group["price"].median())
        min_price = int(group["price"].min())
        max_price = int(group["price"].max())
        avg_area = round(group["surface_habitable"].mean())

        summary_text = (
            f"Property price summary for {neighborhood}, {city}: based on {len(group)} properties for sale "
            f"(average size {avg_area} m²), the average total property price is {avg_price:,} MAD "
            f"and the median property price is {median_price:,} MAD "
            f"(ranging from {min_price:,} MAD to {max_price:,} MAD)."
        )
        chunks.append({
            "text": summary_text,
            "page_number": 1,
            "source": f"Market Summary ({file_path})",
            "source_type": "market_benchmark",
            "city": city,
            "neighborhood": neighborhood,
        })

    # 7. Sample 500 valid listings with guaranteed non-empty total property prices
    sampled_df = df.sample(n=min(sample_size, len(df)), random_state=random_state)

    for idx, row in sampled_df.iterrows():
        chambres = int(row["chambres"]) if "chambres" in df.columns and pd.notna(row["chambres"]) else "N/A"
        sdb = int(row["salles_de_bain"]) if "salles_de_bain" in df.columns and pd.notna(row["salles_de_bain"]) else "N/A"

        listing_text = (
            f"Property for sale in {row['neighborhood']}, {row['city']}: "
            f"total property price {int(row['price']):,} MAD, "
            f"living area {int(row['surface_habitable'])} m², "
            f"{chambres} bedrooms, {sdb} bathrooms, "
            f"condition: {row['condition_clean'] or 'unspecified'}, "
            f"standing: {row['standing_clean'] or 'unspecified'}."
        )
        chunks.append({
            "text": listing_text,
            "page_number": int(idx) + 2,
            "source": f"Avito Listings ({file_path})",
            "source_type": "market_listing",
            "city": row["city"],
            "neighborhood": row["neighborhood"],
        })

    print(
        f"CSV Audit -> Raw rows: {raw_count:,} | Valid sales after cleaning: {clean_count:,} "
        f"| Generated chunks: {len(chunks)} ({len(chunks) - len(sampled_df)} benchmarks + {len(sampled_df)} listings)"
    )
    return chunks

if __name__ == "__main__":
    chunks = load_and_process_kaggle_csv()

    print(f"\nTotal chunks ready for Qdrant: {len(chunks)}")

    # Preview 2 aggregated neighborhood benchmarks
    benchmarks = [c for c in chunks if c["source_type"] == "market_benchmark"]
    print("\n--- SAMPLE BENCHMARK CHUNKS ---")
    for item in benchmarks[:2]:
        print(item)

    # Preview 2 individual property listings
    listings = [c for c in chunks if c["source_type"] == "market_listing"]
    print("\n--- SAMPLE LISTING CHUNKS ---")
    for item in listings[:2]:
        print(item)