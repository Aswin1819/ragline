# ruff: noqa: E501  (contract clauses are kept one per line, as written, inside HTML strings)
"""Build the legal scenario PDFs (fictional contracts) into examples/scenarios/legal/.

    python examples/scenarios/build_legal_pdfs.py

* Three text PDFs (master agreement, data processing addendum, amendment) are
  printed from HTML by headless Chromium (Playwright), so they have a real text
  layer and real page numbers, like contracts exported from a document system.
* One image-only PDF (a "scanned" NDA) is drawn with Pillow: no text layer, the
  way a signed paper contract arrives after a scanner.
* One PNG (a faxed sub-processor notice), slightly skewed and speckled like a
  real fax, so OCR has to work on an imperfect image.

Every party, clause and number here is invented for testing.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "legal"

CSS = """
@page { size: A4; margin: 22mm 20mm; }
body { font-family: Georgia, serif; font-size: 11pt; line-height: 1.45; }
h1 { font-size: 16pt; } h2 { font-size: 12.5pt; margin-top: 1.2em; }
.pb { page-break-before: always; }
"""

MSA = """
<h1>Master Services Agreement</h1>
<p>Between Larkspur Freight Ltd ("Customer") and Coriander Cloud Ltd ("Supplier").
Agreement reference MSA-2024-117. Effective date: 1 April 2024.</p>
<h2>1. Definitions</h2>
<p>1.1 "Services" means the hosted route-planning platform described in Schedule 1.</p>
<p>1.2 "Fees" means the subscription charges set out in Schedule 2.</p>
<p>1.3 "Customer Data" means all data uploaded to the Services by or for the Customer.</p>
<h2>2. Term</h2>
<p>2.1 This Agreement starts on the effective date and runs for an initial term of three years.
It then renews for successive one-year terms unless either party gives notice under clause 14.</p>
<h2>4. Fees and payment</h2>
<p>4.1 The Supplier invoices the Fees annually in advance.</p>
<p>4.2 The Customer pays each undisputed invoice within 45 days of receipt.</p>
<p>4.3 The Supplier may increase the Fees once per year by no more than 5 percent, with 60 days' written notice.</p>
<h2 class="pb">9. Confidentiality</h2>
<p>9.1 Each party keeps the other party's Confidential Information secret and uses it only to perform this Agreement.</p>
<p>9.2 These obligations survive for five years after this Agreement ends.</p>
<h2>10. Service levels</h2>
<p>10.1 The Supplier makes the Services available 99.9 percent of each calendar month, excluding planned maintenance.</p>
<p>10.2 If availability falls below 99.9 percent, the Customer receives a service credit of 5 percent of the monthly Fees
for each full 0.1 percent below the target, up to 30 percent.</p>
<h2>11. Limitation of liability</h2>
<p>11.1 Each party's total aggregate liability arising out of or in connection with this Agreement is limited to the Fees
paid or payable in the 12 months before the event giving rise to the claim.</p>
<p>11.2 Liability for breach of the data protection obligations in the Data Processing Addendum is limited to three times
the amount in clause 11.1.</p>
<p>11.3 Nothing in this Agreement limits liability for death or personal injury caused by negligence, or for fraud.</p>
<h2 class="pb">14. Termination</h2>
<p>14.1 Either party may terminate this Agreement for convenience by giving 90 days' written notice.</p>
<p>14.2 Either party may terminate immediately if the other party commits a material breach and does not remedy it within 30 days of notice.</p>
<p>14.3 On termination the Supplier returns or deletes Customer Data as set out in the Data Processing Addendum.</p>
<h2>17. Governing law</h2>
<p>17.1 This Agreement is governed by the laws of England and Wales. The courts of London have exclusive jurisdiction.</p>
"""

DPA = """
<h1>Data Processing Addendum</h1>
<p>Addendum to Master Services Agreement MSA-2024-117 between Larkspur Freight Ltd (controller) and
Coriander Cloud Ltd (processor). Effective date: 1 April 2024.</p>
<h2>1. Processing</h2>
<p>1.1 The processor processes personal data only on the controller's documented instructions.</p>
<p>1.2 Categories of data: driver names, work phone numbers and vehicle location data.</p>
<h2>3. Personal data breaches</h2>
<p>3.1 The processor notifies the controller of a personal data breach without undue delay and in any case within
48 hours of becoming aware of it.</p>
<p>3.2 The notice describes the nature of the breach, the data affected and the measures taken.</p>
<h2 class="pb">5. Sub-processors</h2>
<p>5.1 The processor gives the controller 30 days' written notice before adding or replacing a sub-processor.</p>
<p>5.2 The controller may object on reasonable data protection grounds within that period.</p>
<h2>6. Data location</h2>
<p>6.1 Personal data is stored and processed only in the United Kingdom and the European Economic Area.</p>
<h2>8. Return and deletion</h2>
<p>8.1 Within 30 days after the agreement ends, the processor deletes all personal data and certifies the deletion in writing,
unless the controller asks for a copy first.</p>
"""

AMENDMENT = """
<h1>Amendment No. 1 to Master Services Agreement MSA-2024-117</h1>
<p>Between Larkspur Freight Ltd and Coriander Cloud Ltd. Effective date: 1 July 2025.</p>
<p>The parties agree to amend the Master Services Agreement as follows. All other terms stay unchanged.</p>
<h2>1. Limitation of liability</h2>
<p>Clause 11.1 is deleted and replaced with: "Each party's total aggregate liability arising out of or in connection with
this Agreement is limited to the Fees paid or payable in the 24 months before the event giving rise to the claim."</p>
<h2>2. Termination for convenience</h2>
<p>In clause 14.1, "90 days' written notice" is replaced with "60 days' written notice".</p>
<h2>3. Additional service</h2>
<p>Schedule 1 is extended to include the fleet telematics dashboard from 1 July 2025, at an additional annual fee of
18,000 GBP.</p>
"""

NDA_LINES = """MUTUAL NON-DISCLOSURE AGREEMENT
Larkspur Freight Ltd and Pinecrest Robotics Ltd
Dated 14 March 2023

1. Each party may disclose confidential information about
   warehouse automation to the other party.
2. The receiving party keeps it secret for three years
   from the date of disclosure.
3. This agreement is governed by the laws of Scotland.

Signed for both parties (signatures on file).""".splitlines()

FAX_LINES = """CORIANDER CLOUD LTD - NOTICE TO CUSTOMERS
Fax to: Larkspur Freight Ltd, legal department
Date: 3 February 2026

Notice of a new sub-processor under the Data Processing Addendum.
From 5 March 2026 Coriander Cloud will add Brightmoor Analytics Ltd
(Glasgow, United Kingdom) as a sub-processor for route analytics.
Customer Data processed by Brightmoor stays in the United Kingdom.

Objections must reach us by 3 March 2026.""".splitlines()


def html_doc(title: str, body: str) -> str:
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head><body>{body}</body></html>"


CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
]


def build_text_pdfs() -> None:
    from playwright.sync_api import sync_playwright

    # An installed Chrome or Edge is enough; Playwright's own browser download is not needed.
    exe = next((c for c in CHROME_CANDIDATES if Path(c).exists()), None)

    docs = {
        "msa-coriander-2024.pdf": ("Master Services Agreement MSA-2024-117", MSA),
        "dpa-coriander-2024.pdf": ("Data Processing Addendum to MSA-2024-117", DPA),
        "amendment-1-2025.pdf": ("Amendment No. 1 to MSA-2024-117", AMENDMENT),
    }
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=exe) if exe else pw.chromium.launch()
        page = browser.new_page()
        for name, (title, body) in docs.items():
            page.set_content(html_doc(title, body))
            page.pdf(path=str(OUT / name), format="A4", print_background=False)
            print("wrote", name)
        browser.close()


def build_scanned_pdf() -> None:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (1240, 1754), 255)  # A4 at 150 dpi, greyscale like a scanner
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSerif.ttf", 30)
    except OSError:
        font = ImageFont.load_default(size=30)
    y = 160
    for line in NDA_LINES:
        draw.text((140, y), textwrap.shorten(line, 70) if line.strip() else "", fill=20, font=font)
        y += 52
    img.save(OUT / "nda-pinecrest-2023-scan.pdf", "PDF", resolution=150.0)
    print("wrote nda-pinecrest-2023-scan.pdf")


def build_fax_png() -> None:
    import random

    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("L", (1700, 1100), 255)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 34)
    except OSError:
        font = ImageFont.load_default(size=34)
    y = 110
    for line in FAX_LINES:
        draw.text((110, y), line, fill=30, font=font)
        y += 62
    rng = random.Random(7)  # fixed seed: the file is the same on every rebuild
    for _ in range(2500):
        x, yy = rng.randrange(img.width), rng.randrange(img.height)
        draw.point((x, yy), fill=rng.randrange(60, 200))
    img = img.rotate(0.7, fillcolor=255, resample=Image.Resampling.BICUBIC)
    img.save(OUT / "subprocessor-notice-2026-fax.png", optimize=True)
    print("wrote subprocessor-notice-2026-fax.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    build_text_pdfs()
    build_scanned_pdf()
    build_fax_png()
