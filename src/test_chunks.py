from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Sample insurance policy document
document_text = """
Health Insurance Policy

1. Hospitalisation Coverage:
The policy covers hospitalisation expenses up to Rs. 5 lakh.
The insured person must be hospitalised for at least 24 hours.

2. Pre-existing Disease:
Pre-existing diseases are covered after a waiting period
of 36 months, subject to policy conditions.

3. Maternity Benefits:
Maternity expenses are covered after a waiting period
of 24 months, subject to the selected policy benefits.

4. Exclusions:
Cosmetic treatments are not covered under this policy.
Expenses related to non-medical items may also be excluded.
"""

# Step 2: Create a text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=30
)

# Step 3: Split the document
chunks = text_splitter.split_text(document_text)

# Step 4: Display results
print("TOTAL CHUNKS:", len(chunks))

for i, chunk in enumerate(chunks, start=1):

    print(f"\n========== CHUNK {i} ==========")

    print(chunk)
