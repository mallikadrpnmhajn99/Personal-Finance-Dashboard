import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_sample_data():
    """Generate 6 months of realistic expense data."""
    np.random.seed(42)
    
    categories = {
        "Food & Dining": (8000, 1500),
        "Transportation": (3500, 800),
        "Shopping": (5000, 2000),
        "Entertainment": (2500, 1000),
        "Utilities": (2200, 300),
        "Healthcare": (1500, 700),
        "Rent": (15000, 0),
        "Education": (2000, 500),
        "Travel": (4000, 3000),
        "Groceries": (6000, 1000),
    }

    payment_methods = ["Credit Card", "Debit Card", "UPI", "Cash", "Net Banking"]
    descriptions = {
        "Food & Dining": ["Zomato", "Swiggy", "Restaurant", "Cafe Coffee Day", "McDonald's", "KFC"],
        "Transportation": ["Uber", "Ola", "Metro Card", "Fuel", "Auto Rickshaw", "Bus Pass"],
        "Shopping": ["Amazon", "Flipkart", "Myntra", "Local Market", "Reliance Digital", "Big Bazaar"],
        "Entertainment": ["Netflix", "Spotify", "Prime Video", "Movie Tickets", "Hotstar", "Gaming"],
        "Utilities": ["Electricity Bill", "Internet Bill", "Water Bill", "Gas Bill", "Mobile Recharge"],
        "Healthcare": ["Apollo Pharmacy", "Doctor Consultation", "Lab Tests", "Gym Membership"],
        "Rent": ["Monthly Rent"],
        "Education": ["Udemy Course", "Books", "Coaching", "Online Subscription"],
        "Travel": ["Flight Tickets", "Hotel Booking", "MakeMyTrip", "Goibibo"],
        "Groceries": ["Dmart", "Big Basket", "Blinkit", "Zepto", "Local Grocery"],
    }

    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)

    records = []
    current_date = start_date

    income_monthly = 85000  # Monthly salary in INR

    while current_date <= end_date:
        # Add salary at start of month
        if current_date.day == 1:
            records.append({
                "date": current_date,
                "type": "Income",
                "category": "Salary",
                "description": "Monthly Salary",
                "amount": income_monthly + np.random.randint(-5000, 5000),
                "payment_method": "Net Banking",
            })

        # Random expenses each day
        num_transactions = np.random.poisson(2.5)
        for _ in range(num_transactions):
            cat = np.random.choice(list(categories.keys()),
                                   p=[0.15, 0.1, 0.12, 0.08, 0.08, 0.05, 0.15, 0.05, 0.07, 0.15])
            if cat == "Rent" and current_date.day != 5:
                continue
            mean, std = categories[cat]
            if cat == "Rent":
                amount = mean
            else:
                amount = max(50, np.random.normal(mean / 10, std / 10))
            
            records.append({
                "date": current_date,
                "type": "Expense",
                "category": cat,
                "description": np.random.choice(descriptions[cat]),
                "amount": round(amount, 2),
                "payment_method": np.random.choice(payment_methods),
            })

        current_date += timedelta(days=1)

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    print(f"Generated {len(df)} transactions from {start_date.date()} to {end_date.date()}")
    return df


if __name__ == "__main__":
    generate_sample_data()
