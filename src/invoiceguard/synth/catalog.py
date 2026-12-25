"""Random but realistic business data for synthetic invoices: vendors, buyers, items."""

from __future__ import annotations

import random
import string
from dataclasses import dataclass, field

from invoiceguard.validation.gstin import gstin_checksum

STATES = {
    "27": "Maharashtra", "29": "Karnataka", "07": "Delhi", "33": "Tamil Nadu", "24": "Gujarat",
    "09": "Uttar Pradesh", "19": "West Bengal", "36": "Telangana", "32": "Kerala", "08": "Rajasthan",
}
CITIES = {
    "27": ["Mumbai", "Pune", "Nagpur", "Nashik"], "29": ["Bengaluru", "Mysuru", "Hubballi"],
    "07": ["New Delhi", "Dwarka", "Rohini"], "33": ["Chennai", "Coimbatore", "Madurai"],
    "24": ["Ahmedabad", "Surat", "Vadodara"], "09": ["Lucknow", "Noida", "Kanpur"],
    "19": ["Kolkata", "Howrah", "Siliguri"], "36": ["Hyderabad", "Warangal"],
    "32": ["Kochi", "Thiruvananthapuram"], "08": ["Jaipur", "Udaipur", "Jodhpur"],
}
STREETS = ["MG Road", "Station Road", "Industrial Area Phase II", "Gandhi Nagar", "Market Yard",
           "Ring Road", "Nehru Place", "MIDC Estate", "Main Bazaar", "Sector 18", "Anna Salai", "Link Road"]

_PREFIX = ["Shree", "Sai", "Laxmi", "Ganesh", "Om", "Royal", "Metro", "Prime", "Sunrise", "Bharat", "Apex",
           "Vishal", "Krishna", "Annapurna", "Global", "Navkar", "Balaji", "Matrix", "Silverline", "Kaveri"]
_MIDDLE = ["Traders", "Enterprises", "Agencies", "Distributors", "Wholesale", "Supplies", "Industries",
           "Foods", "Stationers", "Electricals", "Hardware", "Trading Co"]
_SUFFIX = ["", "", "Pvt Ltd", "LLP", "& Sons", "Pvt. Ltd."]

# (description, HSN/SAC, base unit price, GST rate %). Grouped by rate so one invoice has one rate.
ITEMS: dict[int, list[tuple[str, str, float]]] = {
    5: [("Basmati Rice 25kg", "1006", 1850), ("Sunflower Oil 15L", "1512", 2100), ("Tea Leaves 1kg", "0902", 380),
        ("Sugar 50kg Bag", "1701", 2150), ("Toor Dal 30kg", "0713", 3300), ("Wheat Flour 50kg", "1101", 1700),
        ("Spices Mix Carton", "0910", 950), ("Cashew Nuts 10kg", "0801", 7800)],
    12: [("A4 Copier Paper 500 Sheets", "4802", 320), ("LED Bulb 9W", "8539", 95), ("Notebook 200 Pages", "4820", 55),
         ("Ayurvedic Tablets Box", "3004", 410), ("Umbrella Large", "6601", 280), ("Packaged Ghee 1L", "0405", 610),
         ("Sewing Thread Box", "5204", 240), ("Cotton Towel Set", "6302", 520)],
    18: [("Ceiling Fan 1200mm", "8414", 1650), ("Printer Toner Cartridge", "8443", 2450), ("Office Chair", "9401", 3800),
         ("USB Keyboard", "8471", 450), ("Hand Sanitizer 5L", "3808", 780), ("Detergent Powder 1kg", "3402", 120),
         ("Copper Wire 90m Coil", "8544", 1950), ("Steel Almirah", "9403", 8900), ("Laptop Bag", "4202", 650),
         ("Biscuits Carton", "1905", 540), ("Annual Maintenance Service", "998719", 2500), ("Courier Charges", "996812", 150),
         ("Ball Pen Box of 10", "9608", 80), ("Paint Emulsion 20L", "3209", 4200)],
    28: [("Cement 50kg Bag", "2523", 390), ("Tyre 145/80 R12", "4011", 3200), ("Air Conditioner 1.5 Ton", "8415", 32500),
         ("Aerated Drinks Crate", "2202", 720), ("Dishwasher Unit", "8422", 28500), ("Wall Putty 40kg", "3214", 830)],
}


def random_pan(rng: random.Random, entity: str | None = None) -> str:
    letters = string.ascii_uppercase
    return ("".join(rng.choice(letters) for _ in range(3)) + (entity or rng.choice("CFP")) + rng.choice(letters)
            + "".join(rng.choice(string.digits) for _ in range(4)) + rng.choice(letters))


def random_gstin(rng: random.Random, state: str) -> str:
    base = state + random_pan(rng) + rng.choice("123") + "Z"
    return base + gstin_checksum(base)


def corrupt_gstin(rng: random.Random, gstin: str) -> str:
    """Change one character so that the checksum fails (a typical typo)."""
    while True:
        i = rng.choice([2, 3, 4, 7, 8, 9, 14])
        pool = string.digits if gstin[i].isdigit() else string.ascii_uppercase
        new = gstin[:i] + rng.choice(pool.replace(gstin[i], "")) + gstin[i + 1:]
        if gstin_checksum(new[:14]) != new[14]:
            return new


@dataclass
class Party:
    name: str
    gstin: str
    state: str
    address: list[str]
    phone: str
    email: str


@dataclass
class Vendor(Party):
    template: str = "T1"
    rate: int = 18
    catalog: list[tuple[str, str, float]] = field(default_factory=list)
    inv_format: str = "INV/{fy}/{n:04d}"
    date_format: str = "%d/%m/%Y"
    amount_style: str = "indian"
    font: str = "arial"
    counter: int = 1


def _address(rng: random.Random, state: str) -> list[str]:
    city = rng.choice(CITIES[state])
    return [f"{rng.randint(1, 450)}, {rng.choice(STREETS)}", f"{city} - {rng.randint(100, 999)}{rng.randint(100, 999)}, {STATES[state]}"]


def make_party(rng: random.Random, name: str | None = None) -> Party:
    state = rng.choice(list(STATES))
    name = name or " ".join(p for p in (rng.choice(_PREFIX), rng.choice(_MIDDLE), rng.choice(_SUFFIX)) if p)
    slug = "".join(c for c in name.lower() if c.isalpha())[:10]
    return Party(name=name, gstin=random_gstin(rng, state), state=state, address=_address(rng, state),
                 phone=f"+91 {rng.randint(70000, 99999)} {rng.randint(10000, 99999)}",
                 email=f"accounts@{slug}.in")


INV_FORMATS = ["INV/{fy}/{n:04d}", "SI-{n:05d}", "{n}", "GST/{n:04d}", "B{n:04d}", "TI/{fy}/{n:03d}", "{fy}-{n:04d}"]
DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d-%b-%Y", "%d %b %Y", "%Y-%m-%d", "%d.%m.%Y"]
FONTS = ["arial", "calibri", "verdana", "tahoma", "times", "georgia", "segoeui"]


def make_vendor(rng: random.Random, template: str) -> Vendor:
    p = make_party(rng)
    rate = rng.choice([5, 12, 18, 18, 28])
    catalog = rng.sample(ITEMS[rate], k=min(len(ITEMS[rate]), rng.randint(4, 7)))
    # Each vendor has its own price level for each item.
    catalog = [(d, h, round(price * rng.uniform(0.85, 1.2), 0)) for d, h, price in catalog]
    return Vendor(**p.__dict__, template=template, rate=rate, catalog=catalog,
                  inv_format=rng.choice(INV_FORMATS), date_format=rng.choice(DATE_FORMATS),
                  amount_style=rng.choice(["indian", "plain", "western"]), font=rng.choice(FONTS),
                  counter=rng.randint(1, 900))
