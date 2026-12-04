import re

def create_chunks(
    raw_text: str,
    chunk_size: int = 800,
    overlap: int = 150
) -> list[dict]:
    page_pattern = r"=====PAGE\s+(\d+)(?:\s*\(Split:\s*\w+\))?====="
    parts = re.split(page_pattern, raw_text)

    all_chunks = []

    for i in range(1, len(parts), 2):
        page_num = int(parts[i])
        body = parts[i + 1]

        # Clean up side headers and excessive whitespace/newlines
        clean_body = re.sub(r"--- (?:LEFT|RIGHT) SIDE ---", "", body)
        clean_body = re.sub(r"\n{2,}", "\n", clean_body).strip()

        # Split the page text into multiple overlapping sub-chunks
        step = chunk_size - overlap
        for chunk_idx, start in enumerate(range(0, len(clean_body), step)):
            sub_text = clean_body[start : start + chunk_size].strip()
            if not sub_text:
                continue

            all_chunks.append({
                "chunk_id": f"page_{page_num}_part_{chunk_idx + 1}",
                "page": page_num,
                "part": chunk_idx + 1,
                "content": sub_text
            })

    return all_chunks

# Example usage:
# chunks = chunk_pages_into_subchunks(raw_text, chunk_size=400, overlap=50)
