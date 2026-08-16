import pandas as pd

from analytics.profiler import profile_dataset


def test_profile_dataset():

    df = pd.DataFrame({

        "Order_ID": [
            1001,
            1002,
            1003
        ],

        "Customer": [
            "A",
            "B",
            "C"
        ],

        "Sales": [
            1000,
            2000,
            3000
        ],

        "Discount": [
            0.10,
            0.20,
            0.15
        ],

        "Region": [
            "West",
            "East",
            "West"
        ]

    })

    profile = profile_dataset(df)

    assert len(profile) == 5

    order_id_type = profile.loc[
        profile["Column"] == "Order_ID",
        "Semantic Type"
    ].iloc[0]

    sales_type = profile.loc[
        profile["Column"] == "Sales",
        "Semantic Type"
    ].iloc[0]

    discount_type = profile.loc[
        profile["Column"] == "Discount",
        "Semantic Type"
    ].iloc[0]

    assert order_id_type == "Identifier"

    assert sales_type == "Currency"

    assert discount_type == "Percentage"