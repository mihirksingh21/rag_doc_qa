"""Generate sample documents (MD, TXT, PDF) for the demo corpus."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DOCS_DIR = ROOT / "data" / "docs"

SAMPLE_MD = """# Acme Corp — Customer Policy Handbook

## Refund Policy

Customers may request a **full refund within 30 days** of purchase.
Refunds are processed within 5–7 business days to the original payment method.
Digital subscriptions are non-refundable after the trial period ends.

## Support

- Email: support@acme.example
- Phone: 1-800-555-0199 (Mon–Fri, 9am–6pm ET)
- Live chat: available on acme.example/help

## Data Retention

We retain customer account data for **24 months** after account closure,
unless a longer period is required by law.
"""

SAMPLE_TXT = """Acme Corp — FAQ (Internal)

Q: What embedding model does our RAG demo use by default?
A: HuggingFace BAAI/bge-small-en-v1.5 for local embeddings.

Q: What LLM provider is configured for offline use?
A: Ollama with llama3.1 when LLM_PROVIDER=ollama.

Q: Who approves security exceptions?
A: The Security team lead and VP Engineering must both approve exceptions.
"""

SAMPLE_PDF_SECTIONS = [
    ("Refund Policy", "Full refunds are available within 30 days of purchase."),
    ("Support Contact", "Email support@acme.example or call 1-800-555-0199."),
    (
        "Warranty",
        "Hardware products include a 12-month limited warranty "
        "covering manufacturing defects.",
    ),
]


def write_markdown_and_txt() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    (DOCS_DIR / "sample_policy.md").write_text(SAMPLE_MD, encoding="utf-8")
    (DOCS_DIR / "sample_faq.txt").write_text(SAMPLE_TXT, encoding="utf-8")
    print(f"Wrote {DOCS_DIR / 'sample_policy.md'}")
    print(f"Wrote {DOCS_DIR / 'sample_faq.txt'}")


def write_pdf() -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "Acme Corp - Product Guide", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.ln(4)

    for title, body in SAMPLE_PDF_SECTIONS:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, title, ln=True)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 6, body)
        pdf.ln(2)

    out = DOCS_DIR / "sample_product_guide.pdf"
    pdf.output(str(out))
    print(f"Wrote {out}")


def main():
    write_markdown_and_txt()
    write_pdf()
    print("\nSample corpus ready. Run: python scripts/ingest_cli.py --reindex")


if __name__ == "__main__":
    main()
