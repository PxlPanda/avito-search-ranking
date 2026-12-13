"""Ранжирование объявлений внутри поисковой выдачи."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker
from polars import col


DATA = Path("data")
KEYS = ["search_id", "item_id"]


def words(column):
    text = col(column).fill_null("").str.to_lowercase().str.replace_all("ё", "е")
    return text.str.extract_all(r"[а-яa-z]+|\d+").list.unique()


def features(rows):
    query = words("query")
    title = words("title")
    common = query.list.set_intersection(title).list.len()

    price = col("price").log1p()
    pctr = col("pctr")
    search = "search_id"
    mean_pctr = pctr.mean().over(search)

    # Сначала считаем сходство и отклонения, затем сравниваем их внутри выдачи.
    values = rows.select(
        search, "pctr", "price", "item_age_days", "category",
        "user_item_views_7d", "user_item_hours_since_view", "user_logcat_views_7d",
        "user_logcat_view_share_7d", "price_vs_user_logcat_median_7d",
        price_gap=price - price.median().over(search),
        user_price_gap=col("price_vs_user_logcat_median_7d").abs(),
        pctr_gap=pctr - mean_pctr,
        pctr_ratio=pctr / mean_pctr.clip(lower_bound=1e-5),
        title_length=col("title").str.len_chars(),
        matching_query=common / query.list.len().clip(lower_bound=1),
        matching_title=common / title.list.len().clip(lower_bound=1),
        same_title=pl.len().over(search, "title"),
    )
    return values.with_columns(
        col("pctr", "matching_query", "matching_title", "user_logcat_views_7d")
        .rank(descending=True).over(search).name.suffix("_rank"),
        col("price", "item_age_days", "user_price_gap")
        .rank().over(search).name.suffix("_rank"),
        median_price_rank=col("price_gap").abs().rank().over(search),
    ).drop(search).cast(pl.Float32)


def ndcg_at_10(rows, scores):
    discounts = 1 / np.log2(np.arange(2, 12))

    def dcg(labels):
        top = labels[:10]
        return np.dot(top, discounts[:len(top)])

    ranked = rows.select(*KEYS, "target").with_columns(pl.Series("score", scores))
    ranked = ranked.sort(["search_id", "score", "item_id"], descending=[False, True, False])
    groups = ranked.group_by("search_id").agg("target")
    results = []
    for labels in groups["target"].to_list():
        if any(labels):
            results.append(dcg(labels) / dcg(sorted(labels, reverse=True)))
    return np.mean(results)


def train_model(train):
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=180,
        learning_rate=0.1,
        depth=6,
        random_seed=42,
        verbose=60,
        allow_writing_files=False,
    )
    model.fit(
        features(train).to_numpy(),
        train["target"].to_numpy(),
        group_id=train["search_id"].rle_id().to_numpy(),
    )
    return model


def save_submission(test, scores):
    template = pl.read_csv(DATA / "sample_submission.csv", columns=KEYS)
    predictions = test.select(KEYS).with_columns(pl.Series("score", scores))
    result = template.join(predictions, on=KEYS, how="left", validate="1:1", maintain_order="left")
    if len(result) != len(test) or not np.isfinite(result["score"].to_numpy()).all():
        raise ValueError("Проверьте пары search_id, item_id и значения score")
    result.write_csv("submission.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Проверить модель на днях 3 и 4")
    args = parser.parse_args()

    rows = pl.read_csv(DATA / "train.csv.gz", infer_schema_length=20_000)
    # Выдачи без действий не влияют на NDCG и не задают порядка между объявлениями.
    rows = rows.filter(col("target").max().over("search_id") > 0).sort(KEYS)

    if args.validate:
        train = rows.filter(col("day") < 3)
        valid = rows.filter(col("day") >= 3)
        model = train_model(train)
        scores = model.predict(features(valid).to_numpy())
        print(f'NDCG@10 по pctr    {ndcg_at_10(valid, valid["pctr"]):.6f}')
        print(f"NDCG@10 CatBoost   {ndcg_at_10(valid, scores):.6f}")
    else:
        model = train_model(rows)
        test = pl.read_csv(DATA / "test.csv.gz", infer_schema_length=20_000)
        scores = model.predict(features(test).to_numpy())
        save_submission(test, scores)
        print(f"В submission.csv записано {len(scores)} прогнозов")


if __name__ == "__main__":
    main()
