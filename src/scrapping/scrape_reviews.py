from google_play_scraper import reviews
import pandas as pd


apps = {
    "Tokopedia": "com.tokopedia.tkpd",
    "Shopee": "com.shopee.id"
}


all_reviews = []

for app_name, app_id in apps.items():

    result, continuation_token = reviews(
        app_id,
        lang='id',
        country='id',
        count=3000
    )

    for review in result:
        all_reviews.append({
            "app_name": app_name,
            "review": review['content'],
            "rating": review['score'],
            "review_date": review['at'],
            "thumbs_up": review['thumbsUpCount']
        })


df = pd.DataFrame(all_reviews)

print(df.head())

df.to_csv("data/raw/ecommerce_reviews_raw.csv", index=False)

print("Scraping selesai!")