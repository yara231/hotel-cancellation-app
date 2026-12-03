import pandas as pd

LEAK_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type",
             "required_car_parking_spaces", "country", "booking_changes",
             "days_in_waiting_list", "arrival_date_year"]


def add_features(X):
    """Row-by-row features only: nothing is learned from the data."""
    X = X.copy()
    X["total_nights"] = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
    X["total_guests"] = X["adults"] + X["children"] + X["babies"]
    X["adr_per_person"] = X["adr"] / X["total_guests"].clip(lower=1)
    X["has_agent"] = (X["agent"] != 0).astype(int)
    return X
