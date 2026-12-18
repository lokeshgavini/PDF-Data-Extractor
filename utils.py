import io
from openai import OpenAI
from pydantic import BaseModel, Field

from constants import DEFAULT_MODEL, OPENAI_API_KEY

client = OpenAI(api_key=OPENAI_API_KEY)


class ProductItem(BaseModel):
    description: str | None = None
    quantity: float | None = None
    unit_price: float | None = None
    amount: float | None = None


class InvoiceData(BaseModel):
    invoice_number: str | None = None
    invoice_date: str | None = None
    vendor_name: str | None = None
    customer_name: str | None = None
    product_details: list[ProductItem] = Field(default_factory=list)
    subtotal: float | None = None
    tax_amount: float | None = None
    total_amount: float | None = None


EXTRACTION_PROMPT = """
You are a document extraction expert.

Extract the following information from the uploaded invoice:
1. Invoice number
2. Invoice date
3. Vendor name
4. Customer name
5. Product details (description, quantity, unit price, amount)
6. Subtotal
7. Tax amount
8. Total amount

Rules:
- Return null for missing or unreadable fields.
- Do not invent information.
- Amounts must be plain numbers without currency symbols.
"""


def extract_invoice_from_pdf(file_bytes: bytes, filename: str, model: str = DEFAULT_MODEL) -> InvoiceData:
    """Uploads PDF bytes to OpenAI, extracts structured invoice JSON, and cleans up the remote file."""
    pdf_stream = io.BytesIO(file_bytes)
    pdf_stream.name = filename or "invoice.pdf"

    uploaded_file = client.files.create(
        file=pdf_stream,
        purpose="user_data"
    )

    try:
        response = client.responses.parse(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_file",
                            "file_id": uploaded_file.id
                        },
                        {
                            "type": "input_text",
                            "text": EXTRACTION_PROMPT
                        }
                    ]
                }
            ],
            text_format=InvoiceData,
        )
        return response.output_parsed
    finally:
        # Clean up the file from OpenAI storage after extraction
        try:
            client.files.delete(uploaded_file.id)
        except Exception:
            pass