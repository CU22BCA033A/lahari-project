"""
generate_data.py
----------------
Creates a REALISTIC SYNTHETIC dataset of lost & found reports and loads it
into the SQLite database.

Why synthetic?  We do not have real campus data, so we generate it with rules
that copy real life:
  * busy places (Canteen, Library) have more losses
  * lunch time and evening have more losses
  * sports items are lost at the Sports Ground, books in the Library, etc.
  * about 150 TRUE PAIRS: the same object reported as LOST by the owner and as
    FOUND by someone else, written in DIFFERENT words (owner vs finder).
    The shared 'pair_id' lets us measure matching accuracy later.

Run:  python generate_data.py
"""

import csv
import os
import random
from datetime import datetime, timedelta

import database as db
from config import COLOR_FAMILIES, CSV_PATH, LOCATION_NAMES, LOCATIONS

random.seed(42)   # same "random" data every time -> results are reproducible

NUM_PAIRS = 150        # lost + found of the same object  -> 300 records
NUM_LOST_ONLY = 70     # lost, never found
NUM_FOUND_ONLY = 50    # found, owner never reported
DAYS_OF_HISTORY = 180  # data covers the last 6 months

# ---------------------------------------------------------------
# Item catalogue
#   names    : different words people use for the same item
#   details  : the hidden detail (used as the verification answer)
#   features : visible marks that both owner and finder may mention
#   colors   : realistic colours for this item
# ---------------------------------------------------------------
CATALOG = {
    "Electronics": [
        {"names": ["Mobile Phone", "phone", "smartphone", "mobile"],
         "question": "What is the brand of the phone?",
         "details": ["Samsung", "Redmi", "iPhone", "OnePlus", "Vivo", "Realme", "Oppo"],
         "features": ["a cracked screen", "a transparent back cover", "a cartoon sticker on the back",
                      "a pop socket", "a scratch near the camera", "a broken corner",
                      "a ring holder", "a leather flip cover"],
         "colors": ["Black", "Blue", "White", "Silver", "Green", "Purple"]},
        {"names": ["Earphones", "earbuds", "wireless earbuds", "headphones"],
         "question": "What is the brand of the earphones?",
         "details": ["boAt", "JBL", "Sony", "Realme", "OnePlus", "Noise"],
         "features": ["a small round charging case", "one bud scratched", "a silicone case cover",
                      "a name written on the case", "a keychain hook on the case"],
         "colors": ["Black", "White", "Blue", "Grey"]},
        {"names": ["Laptop Charger", "charger", "laptop adapter", "power adapter"],
         "question": "Which laptop brand is the charger for?",
         "details": ["Dell", "HP", "Lenovo", "Asus", "Acer"],
         "features": ["a long cable", "tape wrapped near the plug", "a sticker on the adapter",
                      "a bent pin", "a velcro strap"],
         "colors": ["Black", "White"]},
        {"names": ["Power Bank", "powerbank", "portable charger"],
         "question": "What is the brand of the power bank?",
         "details": ["Mi", "Ambrane", "boAt", "Realme", "Syska"],
         "features": ["a small dent on one side", "a short USB cable tied to it",
                      "LED battery lights", "a sticker of a band"],
         "colors": ["Black", "White", "Blue", "Grey"]},
        {"names": ["Smart Watch", "smartwatch", "fitness band", "digital watch"],
         "question": "What is the brand of the watch?",
         "details": ["Noise", "Fire-Boltt", "Amazfit", "boAt", "Apple"],
         "features": ["a silicone strap", "a scratched dial", "a loose strap buckle",
                      "a metal strap", "a screen guard"],
         "colors": ["Black", "Pink", "Blue", "Grey", "Olive Green"]},
        {"names": ["Calculator", "scientific calculator"],
         "question": "What is the model number written on the calculator?",
         "details": ["fx-991ES", "fx-82MS", "fx-991EX", "fx-100MS"],
         "features": ["a name scratched on the back", "a missing back cover",
                      "a sticker on the lid", "a worn out equals button"],
         "colors": ["Black", "Grey", "Silver"]},
        {"names": ["Pen Drive", "USB drive", "flash drive", "pendrive"],
         "question": "What is the brand and size of the pen drive?",
         "details": ["SanDisk 32GB", "HP 16GB", "Kingston 64GB", "SanDisk 64GB"],
         "features": ["a small keyring loop", "a missing cap", "a label with initials",
                      "a metal body"],
         "colors": ["Black", "Red", "Silver", "Blue"]},
    ],
    "Books & Stationery": [
        {"names": ["Textbook", "book", "reference book"],
         "question": "What is the subject of the book?",
         "details": ["Data Structures", "Engineering Mathematics", "Python Programming",
                     "Physics", "Economics", "DBMS", "Statistics"],
         "features": ["a brown paper cover", "a torn first page", "notes written in pencil",
                      "a library stamp", "highlighted pages", "a bookmark inside"],
         "colors": ["Brown", "Blue", "White", "Red", "Green"]},
        {"names": ["Notebook", "notes", "long notebook", "spiral notebook"],
         "question": "Which subject's notes are in the notebook?",
         "details": ["Machine Learning", "Accounts", "Chemistry", "Java", "English", "Maths"],
         "features": ["a spiral binding", "a name sticker on the cover", "a coffee stain",
                      "doodles on the last page", "a folded corner"],
         "colors": ["Blue", "Red", "Black", "Yellow", "Multicolor"]},
        {"names": ["Pencil Box", "pencil pouch", "geometry box", "stationery pouch"],
         "question": "What is the brand of the box?",
         "details": ["Camlin", "Faber-Castell", "Classmate", "Doms"],
         "features": ["a zip pouch", "a broken lock", "a pen and eraser inside",
                      "stickers on the lid", "a compass inside"],
         "colors": ["Blue", "Pink", "Black", "Multicolor", "Green"]},
        {"names": ["Lab Record", "record book", "lab file", "practical file"],
         "question": "Which lab is the record for?",
         "details": ["Physics Lab", "Chemistry Lab", "C Programming Lab", "Electronics Lab"],
         "features": ["a plastic cover", "a signature on the first page",
                      "graphs inside", "a torn spine"],
         "colors": ["Blue", "White", "Black", "Brown"]},
    ],
    "ID & Cards": [
        {"names": ["College ID Card", "ID card", "student ID", "identity card"],
         "question": "Which course / department is on the ID card?",
         "details": ["BCA", "BBA", "B.Com", "B.Sc", "MCA", "B.Tech CSE", "MBA"],
         "features": ["a lanyard tag", "a plastic holder", "a red tag", "a blue lanyard",
                      "a photo of a girl", "a photo of a boy"],
         "colors": ["Red", "Blue", "White", "Black"]},
        {"names": ["ATM Card", "debit card", "bank card"],
         "question": "Which bank is the card from?",
         "details": ["SBI", "HDFC", "ICICI", "Canara Bank", "Axis Bank"],
         "features": ["a chip", "a scratched signature strip", "a contactless symbol"],
         "colors": ["Blue", "Silver", "Maroon", "Black"]},
        {"names": ["Bus Pass", "travel pass", "metro card"],
         "question": "What route or number is on the pass?",
         "details": ["Route 12", "Route 5", "Route 21", "Route 8", "Metro Purple Line"],
         "features": ["a plastic cover", "a laminated sheet", "a photo stuck on it"],
         "colors": ["Yellow", "White", "Green", "Purple"]},
        {"names": ["Library Card", "library ticket"],
         "question": "What is written on the back of the card?",
         "details": ["central library", "reading room", "book bank"],
         "features": ["a barcode", "a punched hole", "a signature on it"],
         "colors": ["White", "Yellow", "Blue"]},
    ],
    "Bags": [
        {"names": ["Backpack", "bag", "college bag", "school bag"],
         "question": "What is the brand of the bag?",
         "details": ["Wildcraft", "American Tourister", "Skybags", "Puma", "Nike", "Safari"],
         "features": ["a broken zip", "a keychain on the zip", "a water bottle pocket",
                      "a torn strap", "books inside", "a rain cover"],
         "colors": ["Black", "Navy Blue", "Grey", "Red", "Olive Green", "Maroon"]},
        {"names": ["Laptop Bag", "laptop sleeve", "office bag"],
         "question": "What is the brand of the laptop bag?",
         "details": ["HP", "Dell", "Lenovo", "Targus", "Wildcraft"],
         "features": ["a padded compartment", "a shoulder strap", "a charger inside",
                      "a broken handle"],
         "colors": ["Black", "Grey", "Navy Blue"]},
        {"names": ["Tote Bag", "cloth bag", "handbag", "jute bag"],
         "question": "What is printed on the bag?",
         "details": ["a sunflower", "a cat", "a quote", "a city name", "a flower design"],
         "features": ["long handles", "a small inside pocket", "a button closure",
                      "a stain at the bottom"],
         "colors": ["Beige", "White", "Pink", "Yellow", "Multicolor"]},
        {"names": ["Lunch Bag", "tiffin bag", "lunch box"],
         "question": "What brand is the tiffin box inside?",
         "details": ["Milton", "Tupperware", "Cello", "Signoraware"],
         "features": ["a steel tiffin inside", "a spoon inside", "an insulated cover",
                      "a zip on top"],
         "colors": ["Blue", "Red", "Green", "Pink", "Black"]},
    ],
    "Clothing": [
        {"names": ["Hoodie", "sweatshirt", "hooded jacket"],
         "question": "What is the brand of the hoodie?",
         "details": ["H&M", "Puma", "Adidas", "Roadster", "Nike", "Max"],
         "features": ["a front pocket", "a print on the back", "torn sleeves",
                      "a zip in the front", "drawstrings missing"],
         "colors": ["Black", "Grey", "Navy Blue", "Maroon", "Olive Green"]},
        {"names": ["Jacket", "denim jacket", "winter jacket", "windcheater"],
         "question": "What is the brand of the jacket?",
         "details": ["Levis", "Wrangler", "Decathlon", "Monte Carlo", "Zara"],
         "features": ["a broken zip", "a badge on the arm", "inner fleece lining",
                      "a missing button", "a hood"],
         "colors": ["Blue", "Black", "Brown", "Olive Green", "Grey"]},
        {"names": ["Sweater", "cardigan", "woollen sweater"],
         "question": "What pattern is on the sweater?",
         "details": ["stripes", "checks", "plain knit", "snowflakes", "diamonds"],
         "features": ["buttons in front", "a V neck", "a hole near the sleeve"],
         "colors": ["Maroon", "Grey", "Beige", "White", "Navy Blue"]},
        {"names": ["Cap", "baseball cap", "hat"],
         "question": "What is written or printed on the cap?",
         "details": ["NY", "a tick logo", "a tiger", "the college logo", "Puma"],
         "features": ["an adjustable strap", "a curved brim", "a sweat mark"],
         "colors": ["Black", "White", "Red", "Navy Blue"]},
        {"names": ["Scarf", "stole", "dupatta"],
         "question": "What is the design of the scarf?",
         "details": ["paisley print", "floral print", "plain with tassels", "checks"],
         "features": ["tassels at the end", "soft cotton cloth", "a small tear"],
         "colors": ["Pink", "Yellow", "White", "Purple", "Multicolor"]},
    ],
    "Accessories": [
        {"names": ["Spectacles", "glasses", "specs", "eyeglasses"],
         "question": "What is written on the spectacles case?",
         "details": ["Lenskart", "Titan Eye Plus", "Ray-Ban", "John Jacobs"],
         "features": ["a black case", "a thin metal frame", "a scratched lens",
                      "a bent arm", "a thick frame"],
         "colors": ["Black", "Brown", "Silver", "Blue"]},
        {"names": ["Sunglasses", "shades", "goggles"],
         "question": "What is the brand of the sunglasses?",
         "details": ["Ray-Ban", "Fastrack", "Vincent Chase", "Oakley"],
         "features": ["a mirror lens", "a cloth pouch", "a scratch on the left lens"],
         "colors": ["Black", "Brown", "Silver"]},
        {"names": ["Wrist Watch", "watch", "analog watch"],
         "question": "What is the brand of the watch?",
         "details": ["Titan", "Fastrack", "Casio", "Sonata", "Timex"],
         "features": ["a leather strap", "a metal chain strap", "a cracked glass",
                      "a round dial", "a square dial"],
         "colors": ["Black", "Brown", "Silver", "Blue"]},
        {"names": ["Umbrella", "folding umbrella"],
         "question": "What is the brand of the umbrella?",
         "details": ["Popy", "Citizen", "John's", "Sun Brand"],
         "features": ["a broken rib", "a wooden handle", "a cover pouch", "a floral print"],
         "colors": ["Black", "Blue", "Red", "Multicolor"]},
        {"names": ["Bracelet", "chain", "earrings", "ring"],
         "question": "What is engraved or attached on it?",
         "details": ["a heart charm", "initials engraved", "a small star", "a pearl"],
         "features": ["a silver chain", "a golden finish", "a small lock clasp"],
         "colors": ["Silver", "Yellow", "Pink"]},
    ],
    "Keys": [
        {"names": ["Bike Key", "scooty key", "two wheeler key", "vehicle key"],
         "question": "What keychain is attached to the key?",
         "details": ["Spider-Man keychain", "football keychain", "bottle opener keychain",
                     "heart keychain", "Royal Enfield keychain", "Honda keychain"],
         "features": ["a rubber cover", "a small ring", "two keys", "a tag with a number"],
         "colors": ["Black", "Silver", "Red", "Blue"]},
        {"names": ["Room Key", "hostel room key", "door key", "key bunch"],
         "question": "What is written on the key tag?",
         "details": ["Room 104", "Room 212", "Room 318", "B-Block 7", "Locker 15"],
         "features": ["three keys on a ring", "a plastic tag", "a small lock key",
                      "a rusted key"],
         "colors": ["Silver", "Yellow", "Red", "Blue"]},
        {"names": ["Locker Key", "cupboard key", "small key"],
         "question": "What number is on the key?",
         "details": ["Locker 23", "Locker 41", "Locker 9", "Locker 56"],
         "features": ["a number tag", "a thin ring", "a blue ribbon"],
         "colors": ["Silver", "Yellow"]},
    ],
    "Water Bottles": [
        {"names": ["Water Bottle", "bottle", "steel bottle", "flask"],
         "question": "What is the brand of the bottle?",
         "details": ["Milton", "Cello", "Borosil", "Tupperware", "Decathlon"],
         "features": ["a dent at the bottom", "stickers on it", "a steel cap",
                      "a carry loop", "a name written with marker"],
         "colors": ["Blue", "Silver", "Black", "Pink", "Green"]},
        {"names": ["Sipper", "sports sipper", "shaker bottle", "gym bottle"],
         "question": "What is the brand of the sipper?",
         "details": ["Decathlon", "Cello", "MuscleBlaze", "Boldfit"],
         "features": ["a straw lid", "a flip cap", "measurement marks", "a broken lid"],
         "colors": ["Black", "Blue", "Orange", "Pink"]},
    ],
    "Wallets": [
        {"names": ["Wallet", "purse", "leather wallet", "money purse"],
         "question": "How much cash or which card is inside the wallet?",
         "details": ["500 rupees", "200 rupees", "1000 rupees", "no cash but a photo",
                     "a metro card", "an SBI card"],
         "features": ["a torn corner", "a coin pocket", "a zip", "worn out leather",
                      "a photo inside", "a button lock"],
         "colors": ["Black", "Brown", "Maroon", "Pink"]},
        {"names": ["Card Holder", "card wallet", "pouch"],
         "question": "Which card is inside the holder?",
         "details": ["an ID card", "a gym card", "an ATM card", "a bus pass"],
         "features": ["a slim leather body", "a small zip", "a keyring"],
         "colors": ["Black", "Brown", "Blue"]},
    ],
    "Sports Items": [
        {"names": ["Cricket Bat", "bat", "cricket bat"],
         "question": "What is the brand sticker on the bat?",
         "details": ["SG", "MRF", "SS", "Kookaburra", "Gray-Nicolls"],
         "features": ["a taped handle", "a crack on the edge", "a rubber grip", "a name on the back"],
         "colors": ["Beige", "Brown", "Black"]},
        {"names": ["Football", "soccer ball", "ball"],
         "question": "What is the brand of the football?",
         "details": ["Nivia", "Adidas", "Nike", "Cosco"],
         "features": ["a name written with marker", "worn out panels", "a small cut"],
         "colors": ["White", "Black", "Yellow", "Multicolor"]},
        {"names": ["Badminton Racket", "racket", "shuttle bat"],
         "question": "What is the brand of the racket?",
         "details": ["Yonex", "Li-Ning", "Victor", "Cosco"],
         "features": ["a cover bag", "a broken string", "a towel grip", "shuttles in the cover"],
         "colors": ["Blue", "Red", "Black", "Orange"]},
        {"names": ["Basketball", "ball"],
         "question": "What is the brand of the basketball?",
         "details": ["Spalding", "Nivia", "Cosco", "Molten"],
         "features": ["worn out grip", "a name written on it", "low air"],
         "colors": ["Orange", "Brown"]},
        {"names": ["Sports Shoes", "shoes", "running shoes", "sneakers"],
         "question": "What is the brand and size of the shoes?",
         "details": ["Nike size 8", "Adidas size 9", "Puma size 7", "Campus size 8"],
         "features": ["muddy soles", "white laces", "a torn heel", "socks inside"],
         "colors": ["White", "Black", "Grey", "Blue"]},
    ],
}

# Where each category is most often lost (realistic patterns)
CATEGORY_HOTSPOTS = {
    "Electronics": ["Library", "Computer Lab", "Canteen", "Classroom Block A"],
    "Books & Stationery": ["Library", "Classroom Block A", "Classroom Block B"],
    "ID & Cards": ["Bus Stop", "Canteen", "Main Gate", "Library"],
    "Bags": ["Canteen", "Bus Stop", "Library", "Auditorium"],
    "Clothing": ["Sports Ground", "Auditorium", "Classroom Block B", "Boys Hostel"],
    "Accessories": ["Canteen", "Library", "Girls Hostel", "Auditorium"],
    "Keys": ["Parking Area", "Boys Hostel", "Girls Hostel", "Canteen"],
    "Water Bottles": ["Sports Ground", "Classroom Block A", "Canteen", "Classroom Block B"],
    "Wallets": ["Canteen", "Bus Stop", "Main Gate", "Parking Area"],
    "Sports Items": ["Sports Ground", "Boys Hostel"],
}

# Overall "busy-ness" of each place
LOCATION_WEIGHTS = {
    "Main Gate": 3, "Bus Stop": 9, "Parking Area": 4, "Admin Office": 3,
    "Library": 14, "Classroom Block A": 10, "Classroom Block B": 9,
    "Computer Lab": 7, "Auditorium": 5, "Canteen": 16, "Sports Ground": 8,
    "Boys Hostel": 6, "Girls Hostel": 5,
}

# How common each category is
CATEGORY_WEIGHTS = {
    "Electronics": 16, "Books & Stationery": 12, "ID & Cards": 12, "Bags": 7,
    "Clothing": 8, "Accessories": 10, "Keys": 9, "Water Bottles": 12,
    "Wallets": 8, "Sports Items": 6,
}

# Hour of day -> weight (peaks at 9-10, lunch 12-14 and evening 16-18)
HOUR_WEIGHTS = {7: 2, 8: 4, 9: 8, 10: 7, 11: 5, 12: 9, 13: 10, 14: 6, 15: 5,
                16: 8, 17: 9, 18: 6, 19: 4, 20: 3, 21: 2, 22: 1}

LOST_TEMPLATES = [
    "I lost my {color} {detail} {name}. It has {f1} and {f2}.",
    "Lost my {name} near the {location}. It is {color} colour, {detail}, with {f1}.",
    "My {color} {name} is missing since {when}. It is a {detail} one and has {f1}.",
    "{color} {name} ({detail}) with {f1} and {f2}. Please contact me if anyone finds it.",
    "Can't find my {name} anywhere, I think I left it in the {location}. It is {color} and has {f2}.",
    "Lost a {detail} {name}, colour {color}. Identification: it has {f1}.",
]

FOUND_TEMPLATES = [
    "Found a {color} {name} near the {location}. It has {f1}.",
    "Someone left a {name} at the {location}. It is {color} and has {f1} and {f2}.",
    "Picked up a {color} {name} with {f2} lying on the floor.",
    "{name} found, {color} colour, it has {f1}. Owner can collect it.",
    "A {color} {name} was found in the {location} {when}. Has {f2}.",
    "Got a {name} ({color}) with {f1}, handed it over to the desk.",
]

WHEN_WORDS = ["yesterday", "this morning", "after lunch", "in the evening", "after class"]

FIRST_NAMES = ["Aarav", "Diya", "Rohan", "Sneha", "Kiran", "Priya", "Arjun", "Meera",
               "Vikram", "Ananya", "Rahul", "Kavya", "Siddharth", "Pooja", "Nikhil",
               "Isha", "Aditya", "Riya", "Manish", "Lahari", "Harsha", "Divya",
               "Suresh", "Neha", "Varun", "Tanvi", "Karthik", "Bhavana"]
LAST_INITIALS = list("ABCDEGKMNPRSTV")
KEPT_AT = ["Security Desk - Main Gate", "Library Front Desk", "Admin Office Room 3",
           "Hostel Warden Office", "Sports Room", "Canteen Counter", "With me (finder)"]


# ---------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------
def weighted_choice(weight_dict):
    keys = list(weight_dict.keys())
    return random.choices(keys, weights=list(weight_dict.values()), k=1)[0]


def random_person():
    name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_INITIALS)}."
    if random.random() < 0.6:
        contact = "9" + "".join(random.choices("0123456789", k=9))       # fake mobile
    else:
        contact = name.split()[0].lower() + str(random.randint(10, 99)) + "@college.edu"
    return name, contact


def pick_location(category):
    """60% from the category's hotspots, otherwise any place by busy-ness."""
    if random.random() < 0.6:
        return random.choice(CATEGORY_HOTSPOTS[category])
    return weighted_choice(LOCATION_WEIGHTS)


def nearby_location(location):
    """Pick one of the 2 closest locations (finder found it a little further away)."""
    x, y = LOCATIONS[location]
    others = sorted((l for l in LOCATION_NAMES if l != location),
                    key=lambda l: (LOCATIONS[l][0] - x) ** 2 + (LOCATIONS[l][1] - y) ** 2)
    return random.choice(others[:2])


def similar_color(color):
    """A colour from the same family (navy blue -> blue)."""
    family = COLOR_FAMILIES[color]
    options = [c for c, f in COLOR_FAMILIES.items() if f == family and c != color]
    return random.choice(options) if options else color


def random_datetime(now):
    """A random lost time within the history window. Weekends are quieter."""
    while True:
        day = now - timedelta(days=random.randint(2, DAYS_OF_HISTORY))
        if day.weekday() == 6 and random.random() < 0.7:   # Sunday: fewer people
            continue
        hour = weighted_choice(HOUR_WEIGHTS)
        return day.replace(hour=hour, minute=random.randint(0, 59), second=0, microsecond=0)


def make_object():
    """Create one physical object with fixed properties."""
    category = weighted_choice(CATEGORY_WEIGHTS)
    template = random.choice(CATALOG[category])
    return {
        "category": category,
        "template": template,
        "detail": random.choice(template["details"]),
        "features": random.sample(template["features"], k=min(2, len(template["features"]))),
        "color": random.choice(template["colors"]),
    }


def describe(obj, templates, location, color, include_detail):
    """Fill a sentence template. The finder never writes the hidden detail."""
    f1, f2 = obj["features"][0], obj["features"][-1]
    text = random.choice(templates).format(
        color=color.lower(), name=random.choice(obj["template"]["names"]).lower(),
        detail=obj["detail"] if include_detail else "", f1=f1, f2=f2,
        location=location, when=random.choice(WHEN_WORDS))
    text = " ".join(text.replace("()", "").replace("a  one", "one").split())
    return text[0].upper() + text[1:]


def make_record(obj, report_type, location, color, when, pair_id=None):
    name, contact = random_person()
    record = {
        "report_type": report_type,
        "item_name": obj["template"]["names"][0] if random.random() < 0.6
                     else random.choice(obj["template"]["names"]).title(),
        "category": obj["category"],
        "description": describe(obj, LOST_TEMPLATES if report_type == "lost" else FOUND_TEMPLATES,
                                location, color, include_detail=(report_type == "lost")),
        "color": color,
        "location": location,
        "date_time": when.strftime("%Y-%m-%d %H:%M:%S"),
        "photo": None,
        "kept_at": None,
        "reporter_name": name,
        "contact": contact,
        "verification_question": None,
        "verification_answer": None,
        "status": "Reported",
        "created_at": (when + timedelta(hours=random.randint(1, 30))).strftime("%Y-%m-%d %H:%M:%S"),
        "returned_at": None,
        "pair_id": pair_id,
    }
    if report_type == "found":
        record["kept_at"] = random.choice(KEPT_AT)
        record["verification_question"] = obj["template"]["question"]
        record["verification_answer"] = obj["detail"]
    return record


# ---------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------
def generate_records():
    now = datetime.now()
    records, claims = [], []

    # 1) TRUE PAIRS
    for pair_id in range(1, NUM_PAIRS + 1):
        obj = make_object()
        lost_location = pick_location(obj["category"])
        lost_time = random_datetime(now)

        # Finder: usually same place, sometimes a nearby place, rarely somewhere else
        r = random.random()
        if r < 0.55:
            found_location = lost_location
        elif r < 0.85:
            found_location = nearby_location(lost_location)
        else:
            found_location = random.choice(LOCATION_NAMES)
        # Finder: usually same colour, sometimes a similar colour, rarely a different one
        r = random.random()
        if r < 0.80:
            found_color = obj["color"]
        elif r < 0.95:
            found_color = similar_color(obj["color"])
        else:
            found_color = random.choice(obj["template"]["colors"])
        # Most items are found within 2 days, some only after 1-3 weeks
        if random.random() < 0.75:
            delay_hours = min(random.expovariate(1 / 30), 24 * 5)
        else:
            delay_hours = random.uniform(24 * 5, 24 * 21)
        found_time = lost_time + timedelta(hours=delay_hours)
        found_time = min(found_time, now - timedelta(hours=2))

        lost = make_record(obj, "lost", lost_location, obj["color"], lost_time, pair_id)
        found = make_record(obj, "found", found_location, found_color, found_time, pair_id)

        # A finder sometimes picks the wrong category (5%)
        if random.random() < 0.05:
            found["category"] = random.choice(list(CATALOG.keys()))

        # Status: older pairs are mostly returned
        age_days = (now - found_time).days
        r = random.random()
        if age_days > 20:
            status = "Returned" if r < 0.80 else ("Claimed" if r < 0.88 else "Matched")
        elif age_days > 5:
            status = "Returned" if r < 0.45 else ("Claimed" if r < 0.70 else "Matched")
        else:
            status = "Returned" if r < 0.15 else ("Claimed" if r < 0.45 else
                                                  ("Matched" if r < 0.80 else "Reported"))
        lost["status"] = found["status"] = status

        if status in ("Claimed", "Returned"):
            claim_time = found_time + timedelta(hours=random.randint(2, 72))
            claims.append({"pair_id": pair_id, "claimant_name": lost["reporter_name"],
                           "claimant_contact": lost["contact"], "answer_given": obj["detail"],
                           "is_correct": 1, "claimed_at": claim_time,
                           "admin_status": "Returned" if status == "Returned" else "Pending"})
        if status == "Returned":
            returned = found_time + timedelta(hours=random.randint(3, 24 * 9))
            returned = min(returned, now - timedelta(hours=1))
            lost["returned_at"] = found["returned_at"] = returned.strftime("%Y-%m-%d %H:%M:%S")

        records.extend([lost, found])

    # 2) LOST ONLY and 3) FOUND ONLY (no partner -> make matching harder)
    for report_type, count in (("lost", NUM_LOST_ONLY), ("found", NUM_FOUND_ONLY)):
        for _ in range(count):
            obj = make_object()
            records.append(make_record(obj, report_type, pick_location(obj["category"]),
                                       obj["color"], random_datetime(now)))

    return records, claims


def load_into_database(records, claims):
    db.reset_database()
    records = sorted(records, key=lambda r: r["created_at"])
    new_ids = db.insert_many_items(records)

    found_id_by_pair, lost_id_by_pair = {}, {}
    for rec, new_id in zip(records, new_ids):
        if rec["pair_id"]:
            target = found_id_by_pair if rec["report_type"] == "found" else lost_id_by_pair
            target[rec["pair_id"]] = new_id

    for c in claims:
        db.insert_claim(found_id_by_pair[c["pair_id"]], c["claimant_name"], c["claimant_contact"],
                        c["answer_given"], c["is_correct"], lost_id_by_pair[c["pair_id"]],
                        c["claimed_at"].strftime("%Y-%m-%d %H:%M:%S"), c["admin_status"])

    # a few WRONG claim attempts (people trying to claim things that are not theirs)
    found_ids = list(found_id_by_pair.values())
    for fid in random.sample(found_ids, 15):
        name, contact = random_person()
        db.insert_claim(fid, name, contact, random.choice(["not sure", "black", "Samsung", "blue one"]),
                        0, None, None, "Rejected")


def save_csv(records):
    """Also save the data as a CSV file (you can open it in Excel)."""
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def main():
    random.seed(42)   # reset the seed so every run gives the same data
    records, claims = generate_records()
    save_csv(records)
    load_into_database(records, claims)
    lost = sum(r["report_type"] == "lost" for r in records)
    print(f"Generated {len(records)} records ({lost} lost, {len(records) - lost} found, "
          f"{NUM_PAIRS} true pairs)")
    print(f"Saved CSV  -> {CSV_PATH}")
    print("Loaded into the database.")


if __name__ == "__main__":
    main()
