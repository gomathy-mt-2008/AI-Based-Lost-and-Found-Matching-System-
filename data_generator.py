"""
Sample Data Generator for AI Lost & Found Matching System
---------------------------------------------------------
Creates realistic sample CSV datasets (`data/lost_items.csv` and
`data/found_items.csv`) with overlapping items described in slightly
different wording so the AI matching engine works immediately out of the box.
"""

import os
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def generate_sample_data(force: bool = False) -> tuple[str, str]:
    os.makedirs(DATA_DIR, exist_ok=True)
    lost_path = os.path.join(DATA_DIR, "lost_items.csv")
    found_path = os.path.join(DATA_DIR, "found_items.csv")

    if not force and os.path.exists(lost_path) and os.path.exists(found_path):
        return lost_path, found_path

    lost_records = [
        {"id": "L-101", "item_name": "Black Leather Wallet", "category": "Wallet", "color": "Black", "brand": "Fossil", "location": "Central Metro Station Platform 2", "date": "2026-12-10", "description": "Bi-fold leather wallet with silver zipper pocket, contains transit card and student ID.", "contact": "alex.r@example.com", "status": "Open"},
        {"id": "L-102", "item_name": "iPhone 15 Pro", "category": "Electronics", "color": "Blue", "brand": "Apple", "location": "City Library Reading Hall", "date": "2026-12-12", "description": "Blue titanium smartphone inside a clear matte silicone case with a small scratch near the camera.", "contact": "priya.m@example.com", "status": "Open"},
        {"id": "L-103", "item_name": "Silver Car Key Fob", "category": "Keys", "color": "Silver", "brand": "Honda", "location": "Main Street Coffee Shop", "date": "2026-12-13", "description": "Honda keyless remote with two house keys and a red woven lanyard attached.", "contact": "marcus.t@example.com", "status": "Open"},
        {"id": "L-104", "item_name": "Canvas Laptop Backpack", "category": "Bag", "color": "Grey", "brand": "North Face", "location": "Greenwood Park Bench", "date": "2026-12-14", "description": "Charcoal grey backpack holding a USB-C charger, spiral notebook, and stainless steel bottle.", "contact": "sara.k@example.com", "status": "Open"},
        {"id": "L-105", "item_name": "Wireless Earbuds Case", "category": "Electronics", "color": "White", "brand": "Apple", "location": "Express Bus Route 42", "date": "2026-12-15", "description": "AirPods Pro white charging case with initials AK engraved lightly on the front.", "contact": "arjun.k@example.com", "status": "Open"},
        {"id": "L-106", "item_name": "Gold Analog Wristwatch", "category": "Jewelry", "color": "Gold", "brand": "Seiko", "location": "Fitness Center Locker Room", "date": "2026-12-16", "description": "Classic round dial gold watch with brown leather strap left near locker 14.", "contact": "linda.w@example.com", "status": "Open"},
        {"id": "L-107", "item_name": "Prescription Eyeglasses", "category": "Accessories", "color": "Black", "brand": "Ray-Ban", "location": "Tech Hub Conference Room B", "date": "2026-12-17", "description": "Rectangular matte black frame glasses inside a hard brown clamshell case.", "contact": "david.l@example.com", "status": "Open"},
        {"id": "L-108", "item_name": "Blue Insulated Water Bottle", "category": "Bottle", "color": "Blue", "brand": "Hydro Flask", "location": "Community Sports Court", "date": "2026-12-18", "description": "32oz navy blue metal bottle with a mountain sticker and straw lid.", "contact": "nina.p@example.com", "status": "Open"},
        {"id": "L-109", "item_name": "Green Umbrella", "category": "Accessories", "color": "Green", "brand": "Totes", "location": "Westgate Mall Food Court", "date": "2026-12-19", "description": "Compact foldable forest green umbrella with wooden handle.", "contact": "omar.h@example.com", "status": "Open"},
        {"id": "L-110", "item_name": "Red Passport Holder", "category": "Documents", "color": "Red", "brand": "Samsonite", "location": "Airport Terminal 1 Gate 6", "date": "2026-12-20", "description": "Crimson zip-around travel document pouch with boarding pass stubs inside.", "contact": "elena.v@example.com", "status": "Open"},
        {"id": "L-111", "item_name": "Mechanical Keyboard", "category": "Electronics", "color": "White", "brand": "Keychron", "location": "Co-Working Space Desk 8", "date": "2026-12-21", "description": "Compact 75 percent wireless keyboard with white and orange keycaps.", "contact": "kevin.c@example.com", "status": "Open"},
        {"id": "L-112", "item_name": "Denim Jacket", "category": "Clothing", "color": "Blue", "brand": "Levi's", "location": "Downtown Cinema Screen 3", "date": "2026-12-22", "description": "Medium wash blue jean jacket size M with a small enamel pin on the lapel.", "contact": "maya.s@example.com", "status": "Open"},
    ]

    found_records = [
        {"id": "F-201", "item_name": "Dark Leather Bi-Fold Wallet", "category": "Wallet", "color": "Black", "brand": "Fossil", "location": "Central Metro Station Turnstile", "date": "2026-12-10", "description": "Found black leather wallet containing a metro transit card and an ID card. Has zippered coin pouch.", "contact": "station.desk@example.com", "status": "Open"},
        {"id": "F-202", "item_name": "Smartphone in Clear Case", "category": "Electronics", "color": "Blue", "brand": "Apple", "location": "City Library Second Floor", "date": "2026-12-12", "description": "Blue iPhone in transparent matte case discovered on a wooden reading desk.", "contact": "library.info@example.com", "status": "Open"},
        {"id": "F-203", "item_name": "Car Keys with Red Lanyard", "category": "Keys", "color": "Silver", "brand": "Honda", "location": "Main Street Coffee Bar", "date": "2026-12-13", "description": "Silver Honda key fob with two brass keys attached to a red fabric strap.", "contact": "coffee.lostfound@example.com", "status": "Open"},
        {"id": "F-204", "item_name": "Grey Backpack with Charger", "category": "Bag", "color": "Grey", "brand": "North Face", "location": "Greenwood Park South Exit", "date": "2026-12-15", "description": "Charcoal canvas backpack found on bench, contains notebook, steel bottle, and laptop cable.", "contact": "park.office@example.com", "status": "Open"},
        {"id": "F-205", "item_name": "White Earphone Charging Case", "category": "Electronics", "color": "White", "brand": "Apple", "location": "Bus Depot Route 42", "date": "2026-12-15", "description": "AirPods case with engraved letters AK spotted under a rear passenger seat.", "contact": "transit.help@example.com", "status": "Open"},
        {"id": "F-206", "item_name": "Brown Strap Gold Watch", "category": "Jewelry", "color": "Gold", "brand": "Seiko", "location": "Fitness Center Front Desk", "date": "2026-12-16", "description": "Analog gold wristwatch found on the bench in the men/women locker area.", "contact": "gym.desk@example.com", "status": "Open"},
        {"id": "F-207", "item_name": "Glasses in Hard Case", "category": "Accessories", "color": "Black", "brand": "Ray-Ban", "location": "Tech Hub Lobby", "date": "2026-12-17", "description": "Black rectangular prescription spectacles inside a brown clamshell box from Conference Room B.", "contact": "security.hub@example.com", "status": "Open"},
        {"id": "F-208", "item_name": "Navy Metal Water Bottle", "category": "Bottle", "color": "Blue", "brand": "Hydro Flask", "location": "Community Sports Complex", "date": "2026-12-18", "description": "Insulated blue bottle with straw cap and hiking mountain sticker near basketball court.", "contact": "sports.desk@example.com", "status": "Open"},
        {"id": "F-209", "item_name": "Foldable Dark Green Umbrella", "category": "Accessories", "color": "Green", "brand": "Unknown", "location": "Westgate Mall Seating Area", "date": "2026-12-19", "description": "Small green umbrella with wooden grip left beside food court table.", "contact": "mall.guest@example.com", "status": "Open"},
        {"id": "F-210", "item_name": "Yellow Running Cap", "category": "Clothing", "color": "Yellow", "brand": "Nike", "location": "Riverside Jogging Trail", "date": "2026-12-19", "description": "Lightweight yellow breathable sports cap found near mile marker 3.", "contact": "park.office@example.com", "status": "Open"},
        {"id": "F-211", "item_name": "Black Power Bank 20000mAh", "category": "Electronics", "color": "Black", "brand": "Anker", "location": "University Auditorium", "date": "2026-12-20", "description": "Heavy black portable charger with dual USB ports left in row F.", "contact": "front.desk@example.com", "status": "Open"},
        {"id": "F-212", "item_name": "Blue Jean Jacket Size M", "category": "Clothing", "color": "Blue", "brand": "Levi's", "location": "Downtown Cinema Box Office", "date": "2026-12-22", "description": "Classic blue denim jacket found after evening show in Screen 3, features small lapel pin.", "contact": "cinema.lost@example.com", "status": "Open"},
    ]

    pd.DataFrame(lost_records).to_csv(lost_path, index=False)
    pd.DataFrame(found_records).to_csv(found_path, index=False)
    return lost_path, found_path


if __name__ == "__main__":
    lp, fp = generate_sample_data(force=True)
    print(f"Generated: {lp}")
    print(f"Generated: {fp}")
