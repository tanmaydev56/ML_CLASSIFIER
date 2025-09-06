import argparse
import pandas as pd
import numpy as np
import re
from sentence_transformers import SentenceTransformer

# Load pretrained embeddings model
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ----- Cleaning -----
def clean_values(values):
    cleaned = []
    for val in values:
        if pd.isna(val):
            continue
        v = str(val).strip()
        v = " ".join(v.split())  # normalize spaces
        if v.lower() in ["n/a", "null", "none", "confidential", "proprietary"]:
            continue
        if len(v) <= 1:
            continue
        cleaned.append(v)
    return cleaned


# ----- Feature Extraction -----
def extract_features(values):
    if not values:
        return {}

    features = {
        "avg_length": np.mean([len(v) for v in values]),
        "digit_ratio": np.mean([sum(c.isdigit() for c in v) / len(v) for v in values if len(v) > 0]),
        "alpha_ratio": np.mean([sum(c.isalpha() for c in v) / len(v) for v in values if len(v) > 0]),
        "space_ratio": np.mean([v.count(" ") / len(v) for v in values if len(v) > 0]),
        "special_char_ratio": np.mean(
            [sum(not c.isalnum() and not c.isspace() for c in v) / len(v) for v in values if len(v) > 0]),
        "has_country_keywords": any(
            any(keyword in v.lower() for keyword in ["country", "nation", "state", "republic"]) for v in values),
        "has_company_keywords": any(any(keyword in v.lower() for keyword in
                                        ["inc", "llc", "corp", "ltd", "company", "co.", "group", "fund", "trust",
                                         "capital", "holdings", "partners"]) for v in values),
        "has_legal_keywords": any(any(keyword in v.lower() for keyword in [
            "spol", "aansprakelijkheid", "actien", "gesellschaft", "akciova",
            "agreement", "legal", "law", "attorney", "advocate", "notary",
            "liability", "partnership", "corporation", "incorporated",
            "shpk", "shk", "shoqeri", "responsabilidad", "sociedad", "anonima",
            "aksionere", "komandite", "colectiva", "simplificada", "unipersonal",
            "akcionarsko", "sociedade", "eirl", "empresa", "individual"
        ]) for v in values),
    }
    return features


# ----- Pattern-based Classification -----
# def pattern_based_classification(values):
#     if not values:
#         return "other", 0.0
#
#     confidences = {}
#
#     # Phone number detection
#     phone_confidence = is_phone_number(values)
#     confidences["phoneNumber"] = phone_confidence
#
#     # Country detection
#     country_confidence = is_country(values)
#     confidences["country"] = country_confidence
#
#     # Company detection
#     company_confidence = is_company(values)
#     confidences["companyName"] = company_confidence
#
#     # Date detection
#     date_confidence = is_date(values)
#     confidences["date"] = date_confidence
#
#     # Legal entity detection
#     legal_confidence = is_legal(values)
#     confidences["legalEntity"] = legal_confidence
#
#     # Find the best match
#     if not any(confidences.values()):
#         return "other", 0.0
#
#     best_label = max(confidences, key=confidences.get)
#     best_confidence = confidences[best_label]
#
#     return best_label, best_confidence


# ----- Feature-based Classification -----
def pattern_based_classification(values):
    if not values:
        return "other", 0.0

    confidences = {}

    # Phone number detection
    phone_confidence = is_phone_number(values)
    confidences["phoneNumber"] = min(1.0, phone_confidence)  # Cap at 1.0

    # Country detection
    country_confidence = is_country(values)
    confidences["country"] = min(1.0, country_confidence)  # Cap at 1.0

    # Company detection
    company_confidence = is_company(values)
    confidences["companyName"] = min(1.0, company_confidence)  # Cap at 1.0

    # Date detection
    date_confidence = is_date(values)
    confidences["date"] = min(1.0, date_confidence)  # Cap at 1.0

    # Legal entity detection
    legal_confidence = is_legal(values)
    confidences["legalEntity"] = min(1.0, legal_confidence)  # Cap at 1.0

    # Find the best match
    if not any(confidences.values()):
        return "other", 0.0

    best_label = max(confidences, key=confidences.get)
    best_confidence = confidences[best_label]

    # Only return if confidence is above threshold
    if best_confidence > 0.5:
        return best_label, best_confidence
    else:
        return "other", best_confidence
def feature_based_classification(values):
    if not values:
        return "other", 0.0

    features = extract_features(values)

    # Decision rules based on features
    confidences = {}

    # Phone number features
    if features["digit_ratio"] > 0.6 and features["alpha_ratio"] < 0.2:
        phone_confidence = min(0.9, features["digit_ratio"])
        confidences["phoneNumber"] = phone_confidence

    # Country features
    if features["alpha_ratio"] > 0.8 and features["has_country_keywords"]:
        country_confidence = 0.7
        confidences["country"] = country_confidence

    # Company features
    if (features["alpha_ratio"] > 0.6 and features["has_company_keywords"] and
            features["avg_length"] > 8):
        company_confidence = 0.7
        confidences["companyName"] = company_confidence

    # Date features
    if 0.3 < features["digit_ratio"] < 0.7 and features["alpha_ratio"] < 0.3:
        date_confidence = 0.6
        confidences["date"] = date_confidence

    # Legal entity features
    if features["has_legal_keywords"] or (features["alpha_ratio"] > 0.7 and features["avg_length"] < 10):
        legal_confidence = 0.6
        confidences["legalEntity"] = legal_confidence

    # If no specific patterns found, return other
    if not confidences:
        return "other", 0.3  # Low confidence for other

    best_label = max(confidences, key=confidences.get)
    best_confidence = confidences[best_label]

    return best_label, best_confidence


# ----- Semantic-based Classification -----
def semantic_classification(values):
    if not values:
        return "other", 0.0

    sample_texts = values[:min(50, len(values))]
    embeddings = embedder.encode(sample_texts)

    prototypes = {
        "country": ["india", "germany", "united states", "france", "china", "japan", "brazil"],
        "companyName": ["google", "microsoft", "apple", "amazon", "infosys", "tcs", "ibm"],
        "phoneNumber": ["+91 9876543210", "+1 475-216-2114", "08012345678", "1234567890", "+44 20 7946 0958"],
        "date": ["2020-01-01", "06/09/2025", "jan 1 2023", "15-03-2022", "20231225"],
        "legalEntity": ["gmbh", "llc", "inc", "ltd", "ag", "spol", "aansprakelijkheid",
                        "shpk", "shk", "eirl", "sociedad", "anonima", "responsabilidad"],
    }

    avg_sim = {}
    for label, examples in prototypes.items():
        proto_emb = embedder.encode(examples)
        sims = np.inner(embeddings, proto_emb).max(axis=1)
        avg_sim[label] = np.mean(sims)

    best_label = max(avg_sim, key=avg_sim.get)
    best_confidence = avg_sim[best_label]

    if best_confidence < 0.2:
        return "other", best_confidence

    return best_label, best_confidence


# ----- Ensemble Classification -----
# def ensemble_classification(values):
#     # Get predictions from multiple methods
#     predictions = []
#
#     # Method 1: Pattern-based
#     pattern_pred, pattern_conf = pattern_based_classification(values)
#     predictions.append((pattern_pred, pattern_conf))
#
#     # Method 2: Feature-based
#     feature_pred, feature_conf = feature_based_classification(values)
#     predictions.append((feature_pred, feature_conf))
#
#     # Method 3: Semantic-based
#     semantic_pred, semantic_conf = semantic_classification(values)
#     predictions.append((semantic_pred, semantic_conf))
#
#     # Weighted voting
#     weighted_votes = {}
#     for pred, conf in predictions:
#         weighted_votes[pred] = weighted_votes.get(pred, 0) + conf
#
#     # Return prediction with highest weighted confidence
#     best_label, total_confidence = max(weighted_votes.items(), key=lambda x: x[1])
#     avg_confidence = total_confidence / len(predictions)
#
#     return best_label, avg_confidence


# ----- Individual Detection Functions (return confidence scores) -----
def ensemble_classification(values):
    # Get predictions from multiple methods
    predictions = []

    # Method 1: Pattern-based (highest priority)
    pattern_pred, pattern_conf = pattern_based_classification(values)
    if pattern_conf > 0.6:  # Give pattern matching higher weight
        pattern_conf = min(1.0, pattern_conf * 1.5)  # Cap at 1.0
    predictions.append((pattern_pred, pattern_conf))

    # Method 2: Feature-based
    feature_pred, feature_conf = feature_based_classification(values)
    predictions.append((feature_pred, feature_conf))

    # Method 3: Semantic-based
    semantic_pred, semantic_conf = semantic_classification(values)
    # Reduce weight of semantic classification for highly structured data
    feats = extract_features(values)
    if feats["digit_ratio"] > 0.4:  # If data has many digits
        semantic_conf = max(0.0, semantic_conf * 0.5)  # Ensure non-negative
    predictions.append((semantic_pred, semantic_conf))

    # Debug: Show individual predictions
    print(f"[DEBUG] Pattern: {pattern_pred} ({pattern_conf:.2f}), "
          f"Feature: {feature_pred} ({feature_conf:.2f}), "
          f"Semantic: {semantic_pred} ({semantic_conf:.2f})")

    # Weighted voting with proper normalization
    weighted_votes = {}
    for pred, conf in predictions:
        weighted_votes[pred] = weighted_votes.get(pred, 0) + conf

    # Return prediction with highest weighted confidence
    best_label, total_confidence = max(weighted_votes.items(), key=lambda x: x[1])

    # Normalize confidence to be between 0 and 1
    # Maximum possible total confidence is 3.0 (if all methods return 1.0)
    normalized_confidence = total_confidence / 3.0

    return best_label, normalized_confidence
def is_phone_number(values):
    if not values:
        return 0.0

    # Patterns for phone numbers
    phone_patterns = [
        r'^\+?[0-9]{1,4}?[-.\s]?\(?[0-9]{1,3}?\)?[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,4}[-.\s]?[0-9]{1,9}$',
        r'^\([0-9]{3}\)\s?[0-9]{3}-[0-9]{4}$',
        r'^[0-9]{3}-[0-9]{3}-[0-9]{4}$',
        r'^[0-9]{10,15}$'
    ]

    phone_count = 0
    for val in values:  # Check first 100 values
        for pattern in phone_patterns:
            if re.match(pattern, val.replace(" ", "").replace("-", "").replace("(", "").replace(")", "")):
                phone_count += 1
                break

    return phone_count / min(100, len(values))


def is_country(values):
    if not values:
        return 0.0

    # Load country list
    try:
        with open('countries.txt', 'r', encoding='utf-8') as f:
            countries = set(line.strip().lower() for line in f if line.strip())
    except:
        # Fallback to a list of common countries
        countries = {
            "united states", "china", "india", "japan", "germany", "france",
            "united kingdom", "brazil", "italy", "canada", "australia", "russia",
            "spain", "mexico", "indonesia", "south korea", "turkey", "saudi arabia",
            "switzerland", "nigeria", "poland", "argentina", "sweden", "norway",
            "netherlands", "south africa", "egypt", "israel", "thailand", "vietnam",
            "denmark", "singapore", "malaysia", "philippines", "pakistan", "bangladesh"
        }

    country_count = 0
    for val in values:  # Check first 100 values
        if val.lower() in countries:
            country_count += 1

    return country_count / min(100, len(values))


def is_company(values):
    if not values:
        return 0.0

    # Patterns and keywords for company names
    company_keywords = ["inc", "llc", "corp", "ltd", "company", "co.", "group",
                        "fund", "trust", "capital", "holdings", "partners", "lp",
                        "llp", "plc", "limited", "corporation", "enterprises"]

    company_count = 0
    for val in values:  # Check first 100 values
        # Check for company keywords
        if any(re.search(r'\b' + re.escape(keyword) + r'\b', val.lower()) for keyword in company_keywords):
            company_count += 1
        # Check for legal entity abbreviations at the end
        elif re.search(r'\b(inc|llc|corp|ltd|co|lp|llp|plc)\.?$', val.lower()):
            company_count += 1
        # Check for long names with financial/business terms
        elif len(val) > 20 and any(term in val.lower() for term in
                                   ["investment", "advisory", "management", "financial", "ventures", "international"]):
            company_count += 1

    return company_count / min(100, len(values))


def is_date(values):
    if not values:
        return 0.0

    # Patterns for dates
    date_patterns = [
        r'^\d{4}-\d{2}-\d{2}$',  # YYYY-MM-DD
        r'^\d{2}/\d{2}/\d{4}$',  # MM/DD/YYYY or DD/MM/YYYY
        r'^\d{2}-\d{2}-\d{4}$',  # MM-DD-YYYY or DD-MM-YYYY
        r'^\d{2}\.\d{2}\.\d{4}$',  # MM.DD.YYYY or DD.MM.YYYY
        r'^\d{1,2} [a-z]{3,9} \d{4}$',  # DD Month YYYY
        r'^[a-z]{3,9} \d{1,2}, \d{4}$',  # Month DD, YYYY
        r'^\d{8}$',  # YYYYMMDD
        r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}',  # ISO timestamp
    ]

    month_names = ["jan", "feb", "mar", "apr", "may", "jun",
                   "jul", "aug", "sep", "oct", "nov", "dec"]

    date_count = 0
    for val in values:  # Check first 100 values
        # Check against patterns
        for pattern in date_patterns:
            if re.match(pattern, val.lower()):
                date_count += 1
                break
        else:
            # Check if contains month name
            if any(month in val.lower() for month in month_names):
                date_count += 1

    return date_count / min(100, len(values))


def is_legal(values):
    if not values:
        return 0.0

    # Load legal entity list from file
    try:
        with open('legal.txt', 'r', encoding='utf-8') as f:
            legal_entities = set()
            for line in f:
                line = line.strip().lower()
                if line and not line.startswith('#') and not line.startswith('['):
                    legal_entities.add(line)
    except:
        # Fallback to common legal entities if file not found
        legal_entities = {
            "spol", "aansprakelijkheid", "ab", "ag", "gmbh", "kg", "ohg",
            "ug", "eg", "se", "llp", "llc", "plc", "lc", "pc", "inc", "ltd",
            "corp", "limited", "corporation", "shpk", "shk", "eirl", "sociedad"
        }

    # Legal entity patterns
    legal_patterns = [
        r'\b(spol|aansprakelijkheid|actien|gesellschaft|akciova|shpk|shk|shoqeri)\b',
        r'\b(ag|gmbh|kg|ohg|ug|eg|se|ab|ad|ae|aj|akc)\b',
        r'\b(s\.?a\.?|s\.?p\.?a\.?|s\.?r\.?l\.?|s\.?n\.?c\.?|e\.?i\.?r\.?l\.?)\b',
        r'\b(llp|llc|plc|lc|pc|inc|ltd|corp)\b',
        r'\b(limited liability|limited partnership|general partnership)\b',
        r'\b(responsabilidad|sociedad|anonima|colectiva|simplificada)\b',
    ]

    legal_count = 0
    for val in values:  # Check first 100 values
        # Check if value is in legal entities list
        if val.lower() in legal_entities:
            legal_count += 1
            continue

        # Check against patterns
        for pattern in legal_patterns:
            if re.search(pattern, val.lower()):
                legal_count += 1
                break
        else:
            # Check for legal keywords
            legal_keywords = [
                "spol", "aansprakelijkheid", "actien", "gesellschaft", "akciova",
                "agreement", "legal", "law", "liability", "partnership", "corporation",
                "shpk", "shk", "shoqeri", "responsabilidad", "sociedad", "anonima",
                "aksionere", "komandite", "colectiva", "simplificada", "unipersonal",
                "akcionarsko", "sociedade", "eirl", "empresa", "individual"
            ]
            if any(keyword in val.lower() for keyword in legal_keywords):
                legal_count += 1
            # Check for short abbreviations (2-4 letters) that are common in legal entities
            elif len(val) <= 4 and val.isalpha() and val.isupper():
                legal_count += 1

    return legal_count / min(100, len(values))


# ----- Main Classification Function -----
def classify_column(values):
    if not values:
        return "other", 0.0

    # Use ensemble classification
    predicted, confidence = ensemble_classification(values)

    # Debug information
    feats = extract_features(values)
    print(
        f"[DEBUG] avg_length={feats['avg_length']:.2f}, digit_ratio={feats['digit_ratio']:.2f}, alpha_ratio={feats['alpha_ratio']:.2f}")
    print(f"[DEBUG] Predicted: {predicted} with confidence: {confidence:.2f}")

    return predicted, confidence


# ----- Main -----
def main():
    parser = argparse.ArgumentParser(description="Semantic Column Classifier")
    parser.add_argument("--input", type=str, required=True, help="Path to input file (csv/txt)")
    parser.add_argument("--column", type=str, required=True, help="Column name to classify")
    parser.add_argument("--expected", type=str, required=False, help="Expected semantic label (optional)")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold (default: 0.5)")
    args = parser.parse_args()

    # Read file
    if args.input.endswith(".csv"):
        df = pd.read_csv(args.input)
        if args.column not in df.columns:
            raise ValueError(f"Column '{args.column}' not found in {args.input}")
        values = df[args.column].tolist()
    elif args.input.endswith(".txt"):
        with open(args.input, "r", encoding="utf-8") as f:
            values = [line.strip() for line in f if line.strip()]
    else:
        raise ValueError("Unsupported file format. Use .csv or .txt")

    # Clean & classify
    cleaned = clean_values(values)
    predicted, confidence = classify_column(cleaned)

    print(f"Predicted Label: {predicted} (Confidence: {confidence:.2f})")

    # # Warn if confidence is low
    # if confidence < args.threshold:
    #     print(f"Warning: Low confidence prediction ({confidence:.2f} < {args.threshold})")

    # Optional accuracy check
    if args.expected:
        accuracy = 1.0 if predicted.lower() == args.expected.lower() else 0.0
        print(f"Expected Label: {args.expected}")
        print(f"Accuracy: {accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()