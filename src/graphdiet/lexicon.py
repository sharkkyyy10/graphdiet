"""Shared gazetteers: given names by gender, surnames, company suffixes and name parts.

The world generator draws names from here; the extractor uses the given-name lists the way a real pipeline
would use a gender gazetteer for pronoun agreement.
"""

from __future__ import annotations

# fmt: off
FIRST_F: tuple[str, ...] = (
    "Ada", "Amara", "Anika", "Beatrix", "Bianca", "Camila", "Carmen", "Celia", "Clara", "Daria",
    "Delia", "Edith", "Elena", "Elif", "Esme", "Farah", "Freya", "Greta", "Hana", "Helena",
    "Ines", "Ingrid", "Iris", "Isla", "Jana", "Joanna", "Kaya", "Keiko", "Lara", "Leila",
    "Lena", "Lucia", "Maia", "Marta", "Mei", "Mila", "Nadia", "Naomi", "Nora", "Olga",
    "Paloma", "Petra", "Priya", "Rana", "Rosa", "Ruth", "Sana", "Selma", "Sofia", "Talia",
    "Tamsin", "Thea", "Uma", "Vera", "Wanda", "Yara", "Yasmin", "Zara", "Zofia", "Noemi",
)

FIRST_M: tuple[str, ...] = (
    "Aaron", "Adil", "Anton", "Arjun", "Bruno", "Caspar", "Cyrus", "Dario", "Dmitri", "Elias",
    "Emil", "Enzo", "Felix", "Florin", "Gideon", "Goran", "Hamid", "Hugo", "Idris", "Ivan",
    "Jonas", "Jorge", "Kaito", "Kenji", "Lars", "Leon", "Luca", "Malik", "Marco", "Mateo",
    "Milan", "Nikolai", "Nils", "Omar", "Oskar", "Pablo", "Pavel", "Quentin", "Rafael", "Ravi",
    "Rohan", "Ruben", "Samir", "Sven", "Tariq", "Teodor", "Tomas", "Umar", "Viktor", "Wei",
    "Yannick", "Yusuf", "Zoltan", "Anders", "Basil", "Cormac", "Desmond", "Emeka", "Fabian", "Gunnar",
)

SURNAMES: tuple[str, ...] = (
    "Abara", "Adler", "Alvarez", "Amsel", "Andrade", "Arslan", "Bach", "Balogun", "Barros", "Bekker",
    "Benedek", "Berg", "Blom", "Borg", "Brandt", "Caro", "Castell", "Cerny", "Chandra", "Corvin",
    "Dahl", "Daoud", "Delacroix", "Demir", "Dorn", "Duarte", "Ekdahl", "Elling", "Esposito", "Falk",
    "Farkas", "Fil", "Fischer", "Fonseca", "Galvan", "Garnier", "Gellert", "Grohl", "Haas", "Halvorsen",
    "Hartmann", "Horvat", "Ibarra", "Ito", "Jansen", "Jovanovic", "Kahn", "Kalnins", "Karimi", "Kato",
    "Keller", "Kovacs", "Kraus", "Lange", "Laurent", "Lin", "Lindqvist", "Lozano", "Lund", "Maalouf",
    "Mancini", "Marek", "Medina", "Mendes", "Moreau", "Mori", "Mwangi", "Nagy", "Navarro", "Nemeth",
    "Nielsen", "Novak", "Nwosu", "Okafor", "Olsen", "Oyelaran", "Pajari", "Park", "Pereira", "Petrov",
    "Quast", "Quintero", "Rahman", "Rasmussen", "Reyes", "Rocha", "Rossi", "Ruiz", "Sabo", "Sandoval",
    "Sato", "Schulz", "Serrano", "Silva", "Sokolov", "Soto", "Strand", "Szabo", "Tanaka", "Tavares",
    "Teller", "Toivonen", "Torres", "Ueda", "Ulrich", "Urban", "Vance", "Varga", "Vidal", "Vogel",
    "Volkov", "Wagner", "Walsh", "Weber", "Wiklund", "Xu", "Yamada", "Yilmaz", "Zamora", "Zeller",
    "Zhou", "Ziegler", "Aalto", "Brennan", "Cardenas", "Dvorak", "Eriksen", "Ferrand", "Gallo", "Hoxha",
)

COMPANY_SUFFIXES: tuple[str, ...] = (
    "Systems", "Labs", "Group", "Holdings", "Works", "Dynamics", "Partners", "Logistics",
    "Foods", "Energy", "Robotics", "Materials", "Networks", "Analytics", "Industries",
)

ONSETS: tuple[str, ...] = (
    "Br", "C", "D", "F", "G", "K", "L", "M", "N", "P", "Qu", "R", "S", "St", "T", "V", "Z", "Th", "Gr", "Pl",
)
VOWELS: tuple[str, ...] = ("a", "e", "i", "o", "u", "ae", "io", "ea")
CODAS: tuple[str, ...] = ("n", "r", "l", "x", "s", "nt", "rk", "m", "v", "")
COMPANY_ENDINGS: tuple[str, ...] = ("line", "tek", "ora", "ion", "ix", "ara", "ent", "ova", "ium", "eon")
CITY_ENDINGS: tuple[str, ...] = ("haven", "mora", "dal", "grad", "ton", "ford", "vik", "burg", "ria", "stad")
PRODUCT_WORDS: tuple[str, ...] = (
    "Nova", "Atlas", "Orbit", "Pulse", "Vertex", "Echo", "Helix", "Quanta", "Sable", "Lumen",
    "Cobalt", "Aria", "Zephyr", "Onyx", "Talon", "Vega", "Nimbus", "Prism", "Strata", "Kestrel",
)

# fmt: on

GENDER_OF_FIRST: dict[str, str] = {**{n: "f" for n in FIRST_F}, **{n: "m" for n in FIRST_M}}
