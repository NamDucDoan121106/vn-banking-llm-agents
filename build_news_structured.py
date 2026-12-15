#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI to extract Point-in-Time structured news/disclosures from `news_clean.parquet`."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.features.news_extractor import (
    extract_structured_news,
    merge_structured_news,
    prepare_pit_news_table,
)
from src.llm.client import LLMClient
from src.utils.paths import QUALITY_DIR, RESEARCH_DATA_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Point-in-Time structured news dataset.")
    parser.add_argument("--tickers", nargs="+", default=["VCB"], help="Tickers to extract with LLM.")
    parser.add_argument("--start-date", default="2024-12-01", help="Start effective_date (YYYY-MM-DD).")
    parser.add_argument("--end-date", default="2025-12-31", help="End effective_date (YYYY-MM-DD).")
    parser.add_argument("--model", default="qwen2.5:3b", help="LLM model name.")
    parser.add_argument("--provider", default="ollama", help="LLM provider (ollama, gemini, ...).")
    parser.add_argument("--cache-dir", default="outputs/cache/news_extract", help="Disk cache directory.")
    parser.add_argument("--batch-size", type=int, default=5, help="Articles per LLM batch call.")
    parser.add_argument("--checkpoint-every", type=int, default=15, help="Flush checkpoint parquet every N batches.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    news_path = RESEARCH_DATA_DIR / "news_clean.parquet"
    market_path = RESEARCH_DATA_DIR / "market_merged.parquet"
    out_parquet = RESEARCH_DATA_DIR / "news_structured_pit.parquet"
    out_audit = QUALITY_DIR / "news_pit_extraction_audit.csv"

    df_news = pd.read_parquet(news_path)
    df_market = pd.read_parquet(market_path, columns=["date"])
    trading_days = sorted(pd.to_datetime(df_market["date"]).dt.normalize().unique())

    existing_df = pd.read_parquet(out_parquet) if out_parquet.exists() else None
    skip_ids: set[str] = set()
    if existing_df is not None and not existing_df.empty and "extraction_status" in existing_df.columns:
        skip_ids = set(
            existing_df.loc[existing_df["extraction_status"] == "LLM_EXTRACTED", "article_id"]
            .astype(str)
            .tolist()
        )

    df_prepared = prepare_pit_news_table(df_news, trading_days)
    cw_filtered = df_prepared.attrs.get("cw_filtered_count", 0)
    print(
        f"Prepared {len(df_prepared)} non-CW items (filtered {cw_filtered} CW rows, "
        f"skipping {len(skip_ids)} already extracted). "
        f"Extracting tickers={args.tickers}, window={args.start_date}..{args.end_date}, batch_size={args.batch_size}..."
    )

    is_batched = int(args.batch_size) > 1
    client = LLMClient(
        provider=args.provider,
        model_name=args.model,
        cache_dir=Path(args.cache_dir),
        temperature=0.0,
        seed=42,
        num_ctx=4096 if is_batched else 2048,
        num_predict=1000 if is_batched else 220,
    )

    df_new = extract_structured_news(
        df_prepared=df_prepared,
        client=client,
        tickers=args.tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        progress_every=10,
        batch_size=args.batch_size,
        checkpoint_path=out_parquet,
        checkpoint_every=args.checkpoint_every,
        skip_article_ids=skip_ids,
        existing_df=existing_df,
    )

    df_final = merge_structured_news(existing_df, df_new)

    # Final PIT check before writing
    assert (pd.to_datetime(df_final["effective_date"]) >= pd.to_datetime(df_final["pub_date"])).all()

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out_audit.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(out_parquet, index=False)

    audit = (
        df_final.groupby(["ticker", "doc_category", "extraction_status"], dropna=False)
        .agg(
            count=("article_id", "count"),
            min_effective_date=("effective_date", "min"),
            max_effective_date=("effective_date", "max"),
            mean_sentiment=("sentiment_score", "mean"),
        )
        .reset_index()
    )
    audit.to_csv(out_audit, index=False, encoding="utf-8-sig")

    print(f"Saved structured PIT news: {len(df_final)} rows -> {out_parquet}")
    print(f"Saved extraction audit: {len(audit)} groups -> {out_audit}")
    print(df_final["extraction_status"].value_counts().to_dict())


if __name__ == "__main__":
    main()
