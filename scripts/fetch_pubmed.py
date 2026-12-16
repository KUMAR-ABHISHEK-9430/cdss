"""Download PMC full-text XML for each ICMR STW topic into pubmed/data/pubmed_raw/<Topic>/."""

import os
import re
import time
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

# ================= Configuration =================
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "pubmed" / "data" / "pubmed_raw"
MAX_ARTICLES_PER_TOPIC = 10  #Top evidence articles per condition
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")  # Optional: increases limit from 3 to 10 req/s

ICMR_STW_URL = "https://www.icmr.gov.in/standard-treatment-workflows-stws"
NCBI_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# Fallback conditions if the ICMR portal is temporarily unreachable or behind anti-bot blocks
FALLBACK_STW_TOPICS = [
    "Dengue",
    "Malaria",
    "Pediatric Sepsis",
    "Type 2 Diabetes Mellitus",
    "Hypertension",
    "Community Acquired Pneumonia",
    "Tuberculosis",
    "Acute Coronary Syndrome",
    "Snake Bite Envenomation",
    "Chronic Kidney Disease",
    "Scrub Typhus",
    "Status Epilepticus"
]


# ================= 1. ICMR STW Extractor =================
def clean_medical_topic(raw_text: str) -> str:
    """Removes regulatory prefixes, file extensions, and administrative boilerplate."""
    # Remove PDF extensions and numbering
    text = re.sub(r"\.pdf$", "", raw_text, flags=re.IGNORECASE)
    text = re.sub(r"^\d+[\.\-_)\s]+", "", text)

    # Strip common administrative phrases from STW titles
    boilerplate_patterns = [
        r"standard\s+treatment\s+workflow(s)?(\s+for)?",
        r"clinical\s+management\s+protocol(\s+of)?",
        r"management\s+of",
        r"guidelines\s+for",
        r"icmr",
        r"volume\s+[ivx\d]+",
        r"specialty\s+edition",
    ]
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Clean whitespace and trailing punctuation
    text = re.sub(r"[\(\[\{].*?[\)\]\}]", "", text)  # remove parenthesized codes
    text = re.sub(r"[_\-]+", " ", text)
    return text.strip()


def scrape_icmr_stw_topics() -> list[str]:
    """Scrapes active STW topic names directly from the official ICMR portal."""
    print(f"[*] Accessing ICMR portal: {ICMR_STW_URL}")
    extracted_topics: set[str] = set()

    try:
        response = httpx.get(ICMR_STW_URL, headers=HEADERS, timeout=20, follow_redirects=True)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        # 1. Search anchors pointing to STW PDFs or workflow sub-pages
        for link in soup.find_all("a", href=True):
            href = link["href"]
            title = link.get_text(strip=True)

            if re.search(r"\.pdf$", href, re.I) or "stw" in href.lower():
                cleaned = clean_medical_topic(title)
                if len(cleaned) > 3 and not re.search(r"^(download|view|click|here|home|about)", cleaned, re.I):
                    extracted_topics.add(cleaned)

        # 2. Search tables and list items
        for item in soup.select("table td, ul li"):
            text = item.get_text(strip=True)
            clinical_words = r"(sepsis|fever|syndrome|shock|poisoning|infection|disease|diabetes|hypertension)"
            if re.search(clinical_words, text, re.I):
                cleaned = clean_medical_topic(text)
                if 4 < len(cleaned) < 60:
                    extracted_topics.add(cleaned)

    except Exception as exc:
        print(f"[!] Warning: Failed to parse ICMR live page ({exc}). Using curated fallback topics.")

    final_list = sorted(list(extracted_topics)) if extracted_topics else FALLBACK_STW_TOPICS
    print(f"[+] Total distinct clinical topics identified: {len(final_list)}")
    return final_list


# ================= 2. PubMed Central (PMC) Harvester =================
def search_pmc_for_topic(topic: str, max_results: int) -> list[str]:
    """Queries NCBI ESearch for high-evidence human clinical trials matching the topic."""
    # Query strictly filters for:
    # 1. Human studies
    # 2. High-evidence publication types (Guidelines, Meta-Analyses, Systematic Reviews, RCTs)
    # 3. Open access full-text availability
    # 4. English language
    # 5. Last 10 years (2016-2026)
    clinical_query = (
        f'("{topic}"[Title/Abstract]) '
        f'AND ("2016/01/01"[Date - Publication] : "2026/12/31"[Date - Publication]) '
        f'AND Humans[Mesh] '
        f'AND (Practice Guideline[ptyp] OR Systematic Review[ptyp] '
        f'OR Meta-Analysis[ptyp] OR Randomized Controlled Trial[ptyp]) '
        f'AND open access[filter] '
        f'AND English[lang]'
    )

    params = {
        "db": "pmc",
        "term": clinical_query,
        "retmode": "json",
        "retmax": max_results,
    }
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY

    try:
        resp = httpx.get(NCBI_ESEARCH_URL, params=params, headers=HEADERS, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data.get("esearchresult", {}).get("idlist", [])
    except Exception as e:
        print(f"    [!] Search query failed for '{topic}': {e}")
        return []


def download_pmc_xml(pmc_id: str, destination_path: Path) -> bool:
    """Downloads full-text JATS XML using NCBI EFetch."""
    params = {
        "db": "pmc",
        "id": pmc_id,
        "retmode": "xml"
    }
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY

    try:
        resp = httpx.get(NCBI_EFETCH_URL, params=params, headers=HEADERS, timeout=30)
        resp.raise_for_status()

        # Verify valid XML was returned
        if "<article" not in resp.text:
            return False

        destination_path.write_text(resp.text, encoding="utf-8")
        return True
    except Exception as e:
        print(f"    [!] Download failed for PMC{pmc_id}: {e}")
        return False


# ================= 3. Orchestration Loop =================
def sanitize_filename(name: str) -> str:
    """Replaces unsafe directory/file characters."""
    return re.sub(r'[\\/*?:"<>| ]', "_", name).strip("_")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    topics = [
        "Atrial Fibrillation",
        "Bradyarrythimas",
        "Heart failure",
        "NSTEMI",
        "Stable angina",
        "STEMI",
        "Acute Rhinosinusitis",
        "Chronic Rhinosinusitis",
        "Epistaxis",
        "Hearing Impairment",
        "Neck Space Infection",
        "Otorrhoea",
        "Pharyngitis and Sore Throat",
        "Acute Kidney Injury",
        "Chronic Kidney Disease",
        "Glomerular Diseases",
        "Urinary Tract Infection",
        "Hemodialysis",
        "Peritoneal Dialysis",
        "Acute paralysis",
        "Dementia",
        "Epilepsy",
        "Headache",
        "Neuro-infections",
        "Stroke",
        "Antenatal Diagnosis and Management",
        "Dilatation & Curettage",
        "Fibroids and polyps",
        "Heavy menstrual bleeding",
        "Hysterectomy",
        "Post partum haemorrhage",
        "Acute Encephalitis Syndrome",
        "Dengue fever",
        "Diarrhea",
        "Fever in Children",
        "Sepsis",
        "Severe Acute Malnutrition",
        "Severe pneumonia",
        "Alcohol Use Disorder",
        "Anxiety and OCD",
        "Child and Adolescent Behavioral Disorders",
        "Child and Adolescent Developmental Disorders",
        "Child and Adolescent Emotional Disorders",
        "Depression",
        "Psychotic Disorders",
        "Somatoform Disorders",
        "Asthma",
        "Chronic Obstructive Pulmonary Disease",
        "Respiratory failure",
        "Gross hematuria",
        "Male infertility",
        "Renal & Ureteric Stones",
        "Scrotal swelling",
        "Adult Abdominal Tuberculosis",
        "Adult Lymph Node Tuberculosis",
        "Adult Musculoskeletal Tuberculosis",
        "Adult Pericardial Tuberculosis",
        "Adult Pleural Tuberculosis",
        "Adult Tubercular Meningitis",
        "Cutaneous Tuberculosis",
        "Female Genital Tuberculosis",
        "Genitourinary Tuberculosis",
        "Intraocular Tuberculosis",
        "Intraocular Tuberculosis",
        "ATT Hepatitis",
        "Microbiological Workup for Adult Extrapulmonary TB",
        "Paediatric Abdominal Tuberculosis",
        "Paediatric Intrathoracic Tuberculosis",
        "Paediatric Lymph node Tuberculosis",
        "Paediatric Osteoarticular Tuberculosis",
        "Paediatric Tubercular Meningitis",
        "Acne Roseacea",
        "Alopecia",
        "Bacterial skin Infections",
        "Cutaneous adverse drug reactions",
        "Dermatophytosis",
        "Eczema/Dermatitis",
        "Immunobullous dermatoses",
        "Psoriasis",
        "Rationale use of Topical Steroids",
        "Scabies",
        "Urticaria",
        "Varicella",
        "Herpes",
        "Vitiligo",
        "Diabetic Ketoacidosis",
        "Fragility Fractures",
        "Hyponatremia",
        "Hypothyroidism",
        "Gastrointestinal Bleed",
        "Jaundice",
        "Liver failure",
        "Appendicitis",
        "Common Bile Duct Stone",
        "Diabetic Foot",
        "Gall Stone Disease",
        "Ventral Hernia",
        "Sickle Cell Disease",
        "Haemolytic Anaemia",
        "Female Infertility",
        "Infertility",
        "Neonatal Triage",
        "Neonatal Hypoglycemia",
        "Neonatal Seizures",
        "Neonatal Jaundice",
        "Respiratory Distress in Neonates",
        "Breast Cancer",
        "Oral and Lip Cancer",
        "Lung Cancer",
        "Cataract",
        "Diabetic Retinopathy",
        "Glaucoma",
        "Glaucoma",
        "Supracondylar fracture of Humerus in Children",
        "Orthopaedics ",
        "Acute Scrotum",
        "Congenital Hernia",
        "Constipation",
        "Empyema",
        "Undescended Testes",
        "Acute Limb Ischemia",
        "Chest Trauma",
        "Chronic Lower Limb Ischemia",
        "Surgical Management of Coronary Artery Disease",
        "Surgical Management of Coronary Artery Disease",
        "Head Injury",
        "Spinal Injury",
        "Ankle Fractures",
        "Distal Femur Fractures",
        "Fracture Distal End Radius",
        "Fracture Neck of Femur",
        "Hip Osteoarthritis",
        "Intertrochanteric Femoral Fractures",
        "Lower Back Pain",
        "Neck Pain",
        "Tibial Plateau Fractures",
        "Tachyarrhythmias",
        "Left to Right Shunt Lesions",
        "Hypertension",
        "Community Acquired Pneumonia",
    ]

    total_downloaded = 0
    delay = 0.12 if NCBI_API_KEY else 0.35  # Stay compliant with NCBI rate limits

    for index, topic in enumerate(topics, start=1):
        clean_name = sanitize_filename(topic)
        topic_folder = OUTPUT_DIR / clean_name
        topic_folder.mkdir(parents=True, exist_ok=True)

        print(f"\n[{index}/{len(topics)}] Processing: '{topic}'")
        pmc_ids = search_pmc_for_topic(topic, max_results=MAX_ARTICLES_PER_TOPIC)

        if not pmc_ids:
            print("    [-] No matching high-evidence open-access articles found.")
            continue

        print(f"    [+] Found {len(pmc_ids)} candidate articles: {pmc_ids}")

        for pmc_id in pmc_ids:
            target_file = topic_folder / f"PMC{pmc_id}.xml"

            if target_file.exists():
                print(f"    [~] Already exists: PMC{pmc_id}.xml (Skipping)")
                continue

            success = download_pmc_xml(pmc_id, target_file)
            if success:
                total_downloaded += 1
                print(f"    [✓] Saved: {target_file.relative_to(OUTPUT_DIR)}")

            time.sleep(delay)

    print(f"\n[DONE] Ingestion finished. Downloaded {total_downloaded} full-text XML articles to '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    main()
