import os
import re
import json
import unicodedata
from pathlib import Path
from dotenv import load_dotenv

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from openai import AzureOpenAI   

# ─────────────────────────── configuration ────────────────────────────────
load_dotenv()
AZ_EP   = os.getenv("OPENAI_ENDPOINT")
AZ_KEY  = os.getenv("OPENAI_API_KEY")
AZ_MOD  = os.getenv("OPENAI_MODEL")          
AZ_VER  = os.getenv("OPENAI_API_VERSION")

DOI_EP  = os.getenv("DOCUMENTINTELLIGENCE_ENDPOINT")
DOI_KEY = os.getenv("DOCUMENTINTELLIGENCE_API_KEY")

BASE, PREFIX, START, END = "./", "LIVEDEMO", 1, 1
LOG_FILE   = Path(BASE) / "log.txt"

IMG_EXT = {".png", ".jpg", ".jpeg"}

# ─────────────────────────── clients ───────────────────────────────────────
gpt = AzureOpenAI(api_key=AZ_KEY, azure_endpoint=AZ_EP, api_version=AZ_VER)
ocr = DocumentIntelligenceClient(
    endpoint=DOI_EP,
    credential=AzureKeyCredential(DOI_KEY)
)

# ─────────────────────────── logging ───────────────────────────────────────
def log(msg: str):
    LOG_FILE.open("a", encoding="utf-8").write(msg + "\n")

# ─────────────────── OCR generation ───────────────────────────────────────

def ocr_page(img: Path) -> str:
    with open(img, "rb") as f:
        poll = ocr.begin_analyze_document("prebuilt-read", body=f)
    res = poll.result()
    return "\n".join(
        ln.content for pg in res.pages for ln in pg.lines
    )
    
# ─────────── filtering by OCR text ────────────────────────────────────────
SKIP_WORDS = {
    "transaction", "grab", "cpf", "noa", "history", "payslip",
    "cbs", "ccf", "profile", "inland revenue",
    "driver earnings summary", "gojek", "tada", "daily statement",
    "central provident fund board", "goldbell engineering pte ltd"
}

def skip_ocr(txt: str) -> bool:
    head = "\n".join(txt.splitlines()[:10]).lower()
    return any(w in head for w in SKIP_WORDS)

def clean_ocr(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    s = s.replace('�','')
    return re.sub(r'[ ]{2,}', ' ', s)


# ─────────── JSON scaffolding ─────────────────────────────────────────────
def blank():
    return {
      "Applicant":[{"name":"","nric":"","race":"","nationality":"","date_of_birth":"",
                    "sex":"","marital_status":"","address_street":"","address_floor":"",
                    "address_unit":"","address_postal":"","mobile":"","email":"",
                    "make":"","model":"","vehicle_no":"","ownerID":"",
                    "ownerID_type":"","selling_price":"","loan_amt":"",
                    "loan_tenure":"","interest":"","bank":""}],
      "Guarantor_1":[{"name":"","nric":"","race":"","nationality":"","date_of_birth":"",
                    "sex":"","marital_status":"","address_street":"","address_floor":"",
                    "address_unit":"","address_postal":"","mobile":"","email":"", "relation":""}],
      "Guarantor_2":[{"name":"","nric":"","race":"","nationality":"","date_of_birth":"",
                    "sex":"","marital_status":"","address_street":"","address_floor":"",
                    "address_unit":"","address_postal":"","mobile":"","email":"",
                      "relation":""}]
    }

def merge_into(base: dict, new: dict):
    for k, v in new.items():
        if not v:                 
            continue
        if not base.get(k) or base[k] == "":
            base[k] = v

# ─────────── GPT prompt ────────────────────────────────────────────────────
SYSTEM = (
 "You are processing a multi‑page hire‑purchase submission.\n"
 "Input: CURRENT JSON (fixed schema) + OCR text of one page‑image.\n"
 "Output: **FULL updated JSON**.\n"
 "Rules:\n"
 "• All fields MUST be assigned with **ENGLISH** values ONLY. \n"
 "• If ic_flag is true and the name or nric is almost the same as the current Applicant, merge into current Applicant and do not assign to Guarantor 1 (or 2)\n"
 "• The Applicant array MUST contain exactly **one object**.\n"
 "• If ic_flag is true and the person's name or nric is not same as the Applicant: \n"
    "• If Guarantor 1 is empty, put that person directly under Guarantor 1.\n"
    "• If Guarantor 1 is not empty and the name or nric in the current page is almost the same as the Guarantor 1, merge into current Guarantor 1 and do not assign to Guarantor 2.\n"
    "• If Guarantor 1 is not empty and the name or nric in the current page is completely different from Guarantor 1, assign to Guarantor 2.\n"
 "• race is found under 'Race' & nationality under 'Country of birth' & sex is found as 'M' or 'F' when ic_flag is true. \n"
 "• when ic_back_flag is true and address fields (street & floor & unit & postal) are empty for applicant or guarantor then use them when name matches\n"
 "• if ic_flag is false, then do not assign to guarantor \n"
 "• if sa_flag is true ⇒ name & nric & mobile & email & loan_amount & loan_tenure & interest belong to Applicant.\n"
 "• ownerID & ownerID_type & make & model MUST only BE extracted when lc_flag is true\n"
 "• Guarantor details (address & marital status & relation & mobile & email) are found near 'Guarantor Details' or 'Guarantor Particulars' when ap_flag is true. \n"
 "• bank MUST NOT be extracted when ap_flag is false. It is found near 'application form' \n'"
 "• '#09‑234' → keep in street; floor=09, unit=234.\n"
 "• 'S(503453)' → postal=503453.\n"
 "• Never invent new keys outside the fixed schema and include in JSON; never delete valid and consistent filled values.\n"
 "• Correct common OCR mistakes in nric fields:\n"
    "• If nric length = 9 and starts with '5', '3', or '8', replace the first character with 'S'.\n"
    "• If nric ends with '1', replace the last character with 'I'.\n"
    "• If nric ends with '2', replace the last character with 'Z'.\n"

)

# ── helper to classify pages ───────────────────────────────────
def is_ic(txt: str) -> bool:
    header = "\n".join(txt.splitlines()[:10]).lower()
    return (
        ("identity card no." in header and "seller" not in header)
        or "driving licence" in header
        or "national digital identity card" in header
        or "visit pass" in header
    )

def is_logcard(txt: str) -> bool:
    header = "\n".join(txt.splitlines()[:10]).lower()
    return ("> back to onemotoring" in header or "vehicle registration details" in header)

def is_sa(txt: str) -> bool:
    header = "\n".join(txt.splitlines()[:10]).lower()
    return ("sales agreement" in header or "sale agreement" in header or "customer invoice" in header or "buyer's order" in header)

def is_applicationform(txt: str) -> bool:
    header = "\n".join(txt.splitlines()[:10]).lower()
    return ("application form" in header or "hire purchase proposal" in header)

def is_ic_back(txt: str) -> bool:
    header = "\n".join(txt.splitlines()[:10]).lower()
    return ("nric no." in header and "date of issue" in header) 

# ─────────────────────────── main loop ─────────────────────────────────────
LOG_FILE.unlink(missing_ok=True)

for fid in range(START, END+1):
    folder = Path(BASE) / f"{PREFIX}{fid}"
    if not folder.is_dir():
        continue

    print(f"\n📂 {folder.name}")
    log(f"\n==== FOLDER {folder.name} ====")

    # OCR classify & collect text: SA first
    pages_info: list[dict] = [] 

    for file in sorted(folder.iterdir()):
        if file.suffix.lower() not in IMG_EXT and file.suffix.lower() != ".pdf":
            continue

        # Perform OCR directly on the file (image or PDF)
        with open(file, "rb") as f:
            poll = ocr.begin_analyze_document("prebuilt-read", body=f)
        res = poll.result()

        # Process each page independently
        for page in res.pages:
            page_number = page.page_number  # Get page number
            txt = "\n".join(ln.content for ln in page.lines)  # Extract text from lines
            txt = clean_ocr(txt)  # Clean the OCR text

            if skip_ocr(txt):  # Drop unnecessary pages
                log(f"SKIP_BY_KEYWORD: {file.name} (Page {page_number})")
                continue

            log(f"=== file: {file.name} (Page {page_number}) ===")
            log(f"   PAGE_TEXT:\n{txt}\n")

            # Classify the page based on OCR text
            sa_flag = is_sa(txt)
            head = txt.lower()
            ic_flag = is_ic(head)
            lc_flag = is_logcard(head)
            ap_flag = is_applicationform(head)
            ic_back_flag = is_ic_back(head)

            pages_info.append({
                "file": file,  # Path
                "page_number": page_number,  # Page number
                "txt": txt,  # OCR text
                "sa_flag": sa_flag,  # True / False
                "ic_flag": ic_flag,  # True / False
                "lc_flag": lc_flag,  # True / False
                "ap_flag": ap_flag,  # True / False
                "ic_back_flag": ic_back_flag  # True / False
            })
            log(f"✅SA_FLAG: {sa_flag}, IC_FLAG: {ic_flag}, IC_BACK_FLAG: {ic_back_flag}, LC_FLAG: {lc_flag}, AP_FLAG: {ap_flag}")

    # SA first
    pages_info.sort(key=lambda x: x["sa_flag"], reverse=True)

    # GPT call
    state = blank()
    for idx, page in enumerate(pages_info, 1):
        log(f"=== GPT CALL {idx}/{len(pages_info)} : {page['file'].name} (Page {page['page_number']})")
        payload = {
            "state": state,
            "ocr": page["txt"],
            "ic_flag": page["ic_flag"],
            "lc_flag": page["lc_flag"],
            "sa_flag": page["sa_flag"],
            "ap_flag": page["ap_flag"],
            "ic_back_flag": page["ic_back_flag"]
        }

        rsp = gpt.chat.completions.create(
            model=AZ_MOD,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}
            ],
            temperature=0,
            max_tokens=2048,
            response_format={"type": "json_object"}
        )

        reply = json.loads(rsp.choices[0].message.content)
        log(f"GPT_REPLY:\n {reply.get('state', reply)}\n")

        if isinstance(reply, str):
            try:
                raw = json.loads(reply)
            except json.JSONDecodeError:
                log(f"JSON ERR on {page['file'].name} (Page {page['page_number']})")
                continue
        else:
            raw = reply

        data = raw.get("state", raw)

        # Merge results
        for section in ("Applicant", "Guarantor_1", "Guarantor_2"):
            # Ensure the section data is valid
            section_data = data.get(section, [{}])
            if not section_data or not isinstance(section_data[0], dict):
                section_data = [{}]  # Default to an empty dictionary

            # Preserve existing data if the new data is empty
            if section_data[0]:
                merge_into(state[section][0], section_data[0])
                

        log("STATE_AFTER_MERGE:\n" + json.dumps(state, indent=2))
        log(f"===== END PAGE {page['page_number']}=====")

    # Save final JSON
    out = folder / "final_output.json"
    out.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    print("   ✅ saved", out)


